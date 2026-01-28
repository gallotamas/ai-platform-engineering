# Copyright 2025 CNOE
# SPDX-License-Identifier: Apache-2.0

import logging
import uuid
import re
import httpx
import asyncio
import os
import ast
import json
from typing import Optional, Tuple, List, Dict, Any
from typing_extensions import override
from enum import Enum
from dataclasses import dataclass

from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events.event_queue import EventQueue
from a2a.client import A2AClient, A2ACardResolver
from a2a.types import (
    Message as A2AMessage,
    Task as A2ATask,
    TaskArtifactUpdateEvent,
    TaskArtifactUpdateEvent as A2ATaskArtifactUpdateEvent,
    TaskState,
    TaskStatus,
    TaskStatusUpdateEvent,
    TaskStatusUpdateEvent as A2ATaskStatusUpdateEvent,
    SendStreamingMessageRequest,
    MessageSendParams,
    Artifact,
    Part,
    TextPart,
    DataPart,
)
from a2a.utils import new_agent_text_message, new_task, new_text_artifact
from ai_platform_engineering.multi_agents.platform_engineer.protocol_bindings.a2a.agent import (
    AIPlatformEngineerA2ABinding
)
from ai_platform_engineering.multi_agents.platform_engineer import platform_registry
from ai_platform_engineering.multi_agents.platform_engineer.hax_utils import a2a_parts_to_hax_messages
from ai_platform_engineering.multi_agents.platform_engineer.response_format import PlatformEngineerResponse
from cnoe_agent_utils.tracing import extract_trace_id_from_context
import json

logger = logging.getLogger(__name__)

# Feature flag: Enable structured output with DataPart (A2A Protocol best practice)
ENABLE_STRUCTURED_OUTPUT = os.getenv("ENABLE_STRUCTURED_OUTPUT", "true").lower() == "true"
logger.info(f"🔧 ENABLE_STRUCTURED_OUTPUT: {ENABLE_STRUCTURED_OUTPUT}")


def new_data_artifact(name: str, description: str, data: dict, artifact_id: str = None) -> Artifact:
    """
    Create a new A2A Artifact with structured JSON data using DataPart.

    This is used for responses that follow a schema (like PlatformEngineerResponse)
    where the client should receive native structured data instead of text.

    Args:
        name: Artifact name (e.g., 'final_result')
        description: Human-readable description
        data: Structured JSON data (dict)
        artifact_id: Optional artifact ID (generated if not provided)

    Returns:
        Artifact with DataPart
    """
    return Artifact(
        artifact_id=artifact_id or str(uuid.uuid4()),
        name=name,
        description=description,
        parts=[Part(root=DataPart(data=data))]
    )


class RoutingType(Enum):
    """Types of routing strategies for query execution"""
    DIRECT = "direct"          # Single sub-agent, direct streaming
    PARALLEL = "parallel"      # Multiple sub-agents, parallel streaming
    COMPLEX = "complex"        # Requires Deep Agent orchestration


@dataclass
class RoutingDecision:
    """Routing decision for query execution"""
    type: RoutingType
    agents: List[Tuple[str, str]]  # List of (agent_name, agent_url)
    reason: str = ""


class AIPlatformEngineerA2AExecutor(AgentExecutor):
    """AI Platform Engineer A2A Executor with streaming support for A2A sub-agents."""

    def __init__(self):
        self.agent = AIPlatformEngineerA2ABinding()

        # TODO-based execution plan state
        self._execution_plan_emitted = False
        self._execution_plan_artifact_id = None
        self._latest_execution_plan: list[dict[str, str]] = []

        # Feature flags for different routing approaches
        # Default to DEEP_AGENT_PARALLEL_ORCHESTRATION mode (best performance: 4.94s avg, 29% faster than ENHANCED_STREAMING)
        self.enhanced_streaming_enabled = os.getenv('ENABLE_ENHANCED_STREAMING', 'false').lower() == 'true'
        self.force_deep_agent_orchestration = os.getenv('FORCE_DEEP_AGENT_ORCHESTRATION', 'true').lower() == 'true'
        self.enhanced_orchestration_enabled = os.getenv('ENABLE_ENHANCED_ORCHESTRATION', 'false').lower() == 'true'

        # Determine routing mode based on flags (priority order)
        if self.enhanced_orchestration_enabled:
            self.routing_mode = "DEEP_AGENT_ENHANCED_ORCHESTRATION"
            logger.info("🎛️  Routing Mode: DEEP_AGENT_ENHANCED_ORCHESTRATION - Smart routing + orchestration hints (EXPERIMENTAL)")
        elif self.force_deep_agent_orchestration:
            self.routing_mode = "DEEP_AGENT_PARALLEL_ORCHESTRATION"
            logger.info("🎛️  Routing Mode: DEEP_AGENT_PARALLEL_ORCHESTRATION - All queries via Deep Agent with parallel orchestration (DEFAULT - best performance)")
        elif self.enhanced_streaming_enabled:
            self.routing_mode = "DEEP_AGENT_INTELLIGENT_ROUTING"
            logger.info("🎛️  Routing Mode: DEEP_AGENT_INTELLIGENT_ROUTING - Intelligent routing (DIRECT/PARALLEL/COMPLEX)")
        else:
            self.routing_mode = "DEEP_AGENT_SEQUENTIAL_ORCHESTRATION"
            logger.info("🎛️  Routing Mode: DEEP_AGENT_SEQUENTIAL_ORCHESTRATION - All queries via Deep Agent (original behavior)")

        # Configurable routing keywords via environment variables
        self.knowledge_base_keywords = self._parse_env_keywords(
            'KNOWLEDGE_BASE_KEYWORDS',
            'docs:,@docs'  # Default: docs: or @docs prefix
        )
        self.orchestration_keywords = self._parse_env_keywords(
            'ORCHESTRATION_KEYWORDS',
            'analyze,compare,if,then,create,update,based on,depending on,which,that have'
        )

        logger.info(f"📚 Knowledge base keywords: {self.knowledge_base_keywords}")
        logger.info(f"🔧 Orchestration keywords: {self.orchestration_keywords}")

    def _parse_env_keywords(self, env_var: str, default: str) -> List[str]:
        """Parse comma-separated keywords from environment variable."""
        keywords_str = os.getenv(env_var, default)
        keywords = [kw.strip() for kw in keywords_str.split(',') if kw.strip()]
        return keywords

    def _detect_sub_agent_query(self, query: str) -> Optional[Tuple[str, str]]:
        """
        Detect if a query is targeting a specific A2A sub-agent.

        Returns: (agent_name, agent_url) if detected, None otherwise

        Patterns detected:
        - "show me komodor clusters" -> komodor
        - "list github repos" -> github
        - "using komodor agent" -> komodor
        """
        query_lower = query.lower()
        logger.info(f"🔍 Detecting sub-agent in query: '{query_lower}'")

        # Get all available agents from registry
        available_agents = platform_registry.AGENT_ADDRESS_MAPPING
        logger.info(f"🔍 Available agents: {list(available_agents.keys())}")

        # Check for explicit "using X agent" pattern
        using_pattern = r'using\s+(\w+)\s+agent'
        match = re.search(using_pattern, query_lower)
        if match:
            agent_name = match.group(1)
            logger.info(f"🔍 Found 'using X agent' pattern: {agent_name}")
            if agent_name in available_agents:
                return (agent_name, available_agents[agent_name])

        # Check for agent name mentions in the query
        for agent_name, agent_url in available_agents.items():
            agent_name_lower = agent_name.lower()
            logger.info(f"🔍 Checking if '{agent_name_lower}' is in query...")
            if agent_name_lower in query_lower:
                logger.info(f"🎯 Detected direct sub-agent query for: {agent_name}")
                return (agent_name, agent_url)

        logger.info("🔍 No sub-agent detected in query")
        return None

    def _route_query(self, query: str) -> RoutingDecision:
        """
        Enhanced routing logic to determine query execution strategy.

        Returns:
            RoutingDecision with type (DIRECT/PARALLEL/COMPLEX) and target agents

        Examples:
            - "show me komodor clusters" → DIRECT (komodor - explicit mention)
            - "list github repos and komodor clusters" → PARALLEL (github + komodor - explicit mentions)
            - "analyze clusters and create jira tickets" → COMPLEX (needs Deep Agent orchestration)
            - "who is on call for SRE" → COMPLEX (no explicit agent - Deep Agent will route to PagerDuty + RAG)
        """
        query_lower = query.lower()
        available_agents = platform_registry.AGENT_ADDRESS_MAPPING

        # Check for explicit knowledge base queries (direct to RAG)
        # Use configurable keywords for knowledge base requests
        is_knowledge_base_query = any(
            query_lower.startswith(keyword.lower()) for keyword in self.knowledge_base_keywords
        )

        if is_knowledge_base_query:
            # Direct route to RAG agent for knowledge base queries
            rag_agent_url = available_agents.get('RAG')
            if rag_agent_url:
                logger.info("🎯 Knowledge base query detected, routing directly to RAG")
                return RoutingDecision(
                    type=RoutingType.DIRECT,
                    agents=[('RAG', rag_agent_url)],
                    reason=f"Knowledge base query (matched: {[k for k in self.knowledge_base_keywords if query_lower.startswith(k.lower())][0]}) - direct to RAG"
                )

        # Detect explicitly mentioned agents (by name only)
        # Let Deep Agent handle semantic routing for all other cases
        mentioned_agents = []

        # Check direct agent name mentions
        for agent_name, agent_url in available_agents.items():
            agent_name_lower = agent_name.lower()
            if agent_name_lower in query_lower:
                if (agent_name, agent_url) not in mentioned_agents:
                    mentioned_agents.append((agent_name, agent_url))
                    logger.info(f"🔍 Explicit agent mention: '{agent_name_lower}' → {agent_name}")

        logger.info(f"🎯 Routing analysis: found {len(mentioned_agents)} explicit agent mentions")

        # Routing logic
        # - Knowledge base keywords → Direct to RAG (fast path)
        # - No explicit agents → Deep Agent (handles semantic routing + RAG)
        # - One explicit agent → Direct streaming (fast path)
        # - Multiple explicit agents → Parallel or Deep Agent (depends on complexity)

        if len(mentioned_agents) == 0:
            # No explicit agents mentioned - use Deep Agent for intelligent routing
            # Deep Agent will decide which agents/RAG to query based on the improved prompt
            return RoutingDecision(
                type=RoutingType.COMPLEX,
                agents=[],
                reason="No explicit agents mentioned, using Deep Agent for intelligent routing"
            )

        elif len(mentioned_agents) == 1:
            # Single explicit agent mention, use direct streaming (fast path)
            agent_name, agent_url = mentioned_agents[0]
            return RoutingDecision(
                type=RoutingType.DIRECT,
                agents=mentioned_agents,
                reason=f"Direct streaming from {agent_name}"
            )

        else:
            # Multiple explicit agents mentioned
            # Check if query requires orchestration using configurable keywords
            needs_orchestration = any(keyword.lower() in query_lower for keyword in self.orchestration_keywords)

            if needs_orchestration:
                # Needs Deep Agent for intelligent orchestration
                return RoutingDecision(
                    type=RoutingType.COMPLEX,
                    agents=mentioned_agents,
                    reason=f"Query requires orchestration across {len(mentioned_agents)} agents"
                )
            else:
                # Simple multi-agent query, can stream in parallel
                # E.g., "show me github repos and komodor clusters"
                agent_names = [name for name, _ in mentioned_agents]
                return RoutingDecision(
                    type=RoutingType.PARALLEL,
                    agents=mentioned_agents,
                    reason=f"Parallel streaming from {', '.join(agent_names)}"
                )

    async def _stream_from_sub_agent(
        self,
        agent_url: str,
        query: str,
        task: A2ATask,
        event_queue: EventQueue,
        trace_id: Optional[str] = None
    ) -> None:
        """
        Stream directly from an A2A sub-agent, bypassing Deep Agent.
        This enables token-by-token streaming from the sub-agent to the client.
        """
        logger.info(f"🌊 Streaming directly from sub-agent at {agent_url}")

        httpx_client = httpx.AsyncClient(timeout=httpx.Timeout(300.0))
        try:
            # Fetch agent card
            resolver = A2ACardResolver(httpx_client=httpx_client, base_url=agent_url)
            agent_card = await resolver.get_agent_card()

            # Override the agent card's URL with the correct external URL
            # (agent cards often contain internal URLs like http://0.0.0.0:8000)
            agent_card.url = agent_url
            logger.debug(f"Overriding agent card URL to: {agent_url}")

            # Create A2A client
            client = A2AClient(httpx_client=httpx_client, agent_card=agent_card)

            # Prepare message payload
            message_payload = {
                "message": {
                "role": "user",
                "parts": [{"kind": "text", "text": query}],
                "message_id": str(uuid.uuid4()),
                }
            }

            # Add trace_id to metadata if available
            if trace_id:
                message_payload["message"]["metadata"] = {"trace_id": trace_id}

            # Create streaming request
            streaming_request = SendStreamingMessageRequest(
                id=str(uuid.uuid4()),
                params=MessageSendParams(**message_payload),
            )

            # Send initial working status
            await self._safe_enqueue_event(
                event_queue,
                TaskStatusUpdateEvent(
                    status=TaskStatus(
                        state=TaskState.working,
                        message=new_agent_text_message(
                            "Processing query...",
                            task.context_id,
                            task.id,
                        ),
                    ),
                    final=False,
                    context_id=task.context_id,
                    task_id=task.id,
                )
            )

            # Stream chunks from sub-agent
            accumulated_text = []
            chunk_count = 0
            first_artifact_sent = False  # Track if we've sent the initial artifact
            sub_agent_streaming_artifact_id = None  # Shared artifact ID for sub-agent streaming chunks
            async for response_wrapper in client.send_message_streaming(streaming_request):
                chunk_count += 1
                wrapper_type = type(response_wrapper).__name__
                logger.debug(f"📦 Received stream response #{chunk_count}: {wrapper_type}")

                # Extract event data from Pydantic response model
                try:
                    response_dict = response_wrapper.model_dump()
                    result_data = response_dict.get('result', {})
                    event_kind = result_data.get('kind', '')
                    logger.debug(f"   └─ Event kind: {event_kind}")

                    # Handle artifact-update events (these contain the streaming content!)
                    if event_kind == 'artifact-update':
                        artifact_data = result_data.get('artifact', {})
                        parts_data = artifact_data.get('parts', [])

                        # Extract text from parts
                        texts = []
                        for part in parts_data:
                            if isinstance(part, dict):
                                text_content = part.get('text', '')
                                if text_content:
                                    texts.append(text_content)

                        combined_text = ''.join(texts)
                        if combined_text:
                            logger.debug(f"📝 Extracted {len(combined_text)} chars from artifact")
                            accumulated_text.append(combined_text)

                            # A2A protocol: first artifact must have append=False to create it
                            # Subsequent artifacts use append=True to append to existing artifact
                            if not first_artifact_sent:
                                # First chunk - create new artifact with unique ID
                                artifact = new_text_artifact(
                                    name='streaming_result',
                                    description='Streaming result from sub-agent',
                                    text=combined_text,
                                )
                                sub_agent_streaming_artifact_id = artifact.artifact_id
                                first_artifact_sent = True
                                use_append = False
                                logger.debug(f"📝 Sending FIRST artifact (append=False) with ID: {sub_agent_streaming_artifact_id}")
                            else:
                                # Subsequent chunks - reuse the same artifact ID
                                artifact = new_text_artifact(
                                    name='streaming_result',
                                    description='Streaming result from sub-agent',
                                    text=combined_text,
                                )
                                artifact.artifact_id = sub_agent_streaming_artifact_id
                                use_append = True
                                logger.debug(f"📝 Appending to existing artifact (append=True) with ID: {sub_agent_streaming_artifact_id}")

                            # Forward chunk immediately to client (streaming!)
                            #
# Add small delay after first artifact to ensure it's registered
                            # before subsequent append operations (prevents A2A SDK warnings)
                            if use_append is False:
                                await self._safe_enqueue_event(
                                    event_queue,
                                    TaskArtifactUpdateEvent(
                                        append=use_append,
                                        context_id=task.context_id,
                                        task_id=task.id,
                                        last_chunk=False,
                                        artifact=artifact,
                                    )
                                )
                                # Small delay to ensure artifact is registered in A2A SDK
                                await asyncio.sleep(0.01)  # 10ms
                                logger.debug(f"✅ Streamed FIRST chunk to client (with 10ms buffer): {combined_text[:50]}...")
                            else:
                                await self._safe_enqueue_event(
                                    event_queue,
                                    TaskArtifactUpdateEvent(
                                        append=use_append,
                                        context_id=task.context_id,
                                        task_id=task.id,
                                        last_chunk=False,
                                        artifact=artifact,
                                    )
                                )
                                logger.debug(f"✅ Streamed chunk to client: {combined_text[:50]}...")

                    # Handle status-update events (task completion and content)
                    elif event_kind == 'status-update':
                        status_data = result_data.get('status', {})
                        state = status_data.get('state', '')
                        logger.debug(f"📊 Status update: {state}")

                        # Extract content from status message (if any)
                        # Note: message can be None when status is "completed"
                        message_data = status_data.get('message')
                        parts_data = message_data.get('parts', []) if message_data else []

                        texts = []
                        for part in parts_data:
                            if isinstance(part, dict):
                                text_content = part.get('text', '')
                                if text_content:
                                    texts.append(text_content)

                        combined_text = ''.join(texts)
                        if combined_text:
                            logger.debug(f"📝 Extracted {len(combined_text)} chars from status message")
                            accumulated_text.append(combined_text)

                            # A2A protocol: first artifact must have append=False to create it
                            if not first_artifact_sent:
                                # First chunk - create new artifact with unique ID
                                artifact = new_text_artifact(
                                    name='streaming_result',
                                    description='Streaming result from sub-agent',
                                    text=combined_text,
                                )
                                sub_agent_streaming_artifact_id = artifact.artifact_id
                                first_artifact_sent = True
                                use_append = False
                                logger.debug(f"📝 Sending FIRST artifact (append=False) from status message with ID: {sub_agent_streaming_artifact_id}")
                            else:
                                # Subsequent chunks - reuse the same artifact ID
                                artifact = new_text_artifact(
                                    name='streaming_result',
                                    description='Streaming result from sub-agent',
                                    text=combined_text,
                                )
                                artifact.artifact_id = sub_agent_streaming_artifact_id
                                use_append = True
                                logger.debug(f"📝 Appending status content to artifact (append=True) with ID: {sub_agent_streaming_artifact_id}")

                            # Forward status message content to client
                            await self._safe_enqueue_event(
                                event_queue,
                                TaskArtifactUpdateEvent(
                                    append=use_append,  # First: False (create), subsequent: True (append)
                                    context_id=task.context_id,
                                    task_id=task.id,
                                    last_chunk=False,
                                    artifact=artifact,
                                )
                            )
                            logger.debug(f"✅ Streamed status content to client: {combined_text[:50]}...")

                        if state == 'completed':
                            logger.info(f"🎉 Sub-agent completed with {chunk_count} chunks")
                            # Send final artifact with complete accumulated text
                            # For streaming clients: redundant but safe (they already got chunks)
                            # For non-streaming clients: essential (only way to get complete text)
                            final_text = ''.join(accumulated_text)
                            logger.debug(f"📦 Sending final artifact with {len(final_text)} chars")
                            await self._safe_enqueue_event(
                                event_queue,
                                TaskArtifactUpdateEvent(
                                    append=False,
                                    context_id=task.context_id,
                                    task_id=task.id,
                                    last_chunk=True,
                                    artifact=new_text_artifact(
                                        name='final_result',
                                        description='Complete result from sub-agent',
                                        text=final_text,  # Complete accumulated text for non-streaming clients
                                    ),
                                )
                            )
                            await self._safe_enqueue_event(
                                event_queue,
                                TaskStatusUpdateEvent(
                                    status=TaskStatus(state=TaskState.completed),
                                    final=True,
                                    context_id=task.context_id,
                                    task_id=task.id,
                                )
                            )
                            return

                except Exception as e:
                    logger.error(f"   └─ Error processing stream chunk: {e}")
                    import traceback
                    logger.error(traceback.format_exc())

            # If we exit the loop without receiving 'completed' status, stream ended prematurely
            # Send any accumulated text as final result
            if accumulated_text:
                logger.warning(f"⚠️  Stream ended without completion status, sending {len(accumulated_text)} partial chunks")
                await self._safe_enqueue_event(
                    event_queue,
                    TaskArtifactUpdateEvent(
                        append=False,
                        context_id=task.context_id,
                        task_id=task.id,
                        last_chunk=True,
                        artifact=new_text_artifact(
                            name='partial_result',
                            description='Partial result from sub-agent (stream ended prematurely)',
                            text=" ".join(accumulated_text),
                        ),
                    )
                )
                await self._safe_enqueue_event(
                    event_queue,
                    TaskStatusUpdateEvent(
                        status=TaskStatus(state=TaskState.completed),
                        final=True,
                        context_id=task.context_id,
                        task_id=task.id,
                    )
                )
                logger.info("🏁 Sub-agent streaming completed (with partial results)")
            else:
                logger.warning("⚠️  Stream ended without any results")
                raise Exception("Stream ended without receiving any results")

        except httpx.HTTPStatusError as e:
            # HTTP errors (503, 500, etc.) - these are recoverable, let caller handle fallback
            logger.error(f"❌ HTTP error streaming from sub-agent: {e.response.status_code} - {str(e)}")
            # Don't send failed status - let the caller decide whether to fall back to Deep Agent
            # Just re-raise so the caller can catch and fall back
            raise
        except httpx.RemoteProtocolError as e:
            # Connection closed prematurely (incomplete chunked read, etc.)
            logger.error(f"❌ Connection error streaming from sub-agent: {str(e)}")
            # If we got partial results, send them before re-raising
            if accumulated_text:
                logger.warning(f"⚠️  Sending {len(accumulated_text)} partial chunks before failing over")
                await self._safe_enqueue_event(
                    event_queue,
                    TaskStatusUpdateEvent(
                        status=TaskStatus(
                            state=TaskState.working,
                            message=new_agent_text_message(
                                "Connection lost, falling back to alternative method...",
                                task.context_id,
                                task.id,
                            ),
                        ),
                        final=False,
                        context_id=task.context_id,
                        task_id=task.id,
                    )
                )
            raise
        except Exception as e:
            # Other unexpected errors
            logger.error(f"❌ Unexpected error streaming from sub-agent: {str(e)}")
            import traceback
            logger.error(traceback.format_exc())
            raise
        finally:
            await httpx_client.aclose()

    def _extract_text_from_artifact(self, artifact) -> str:
        """Extract text content from an A2A artifact."""
        texts = []
        parts = getattr(artifact, "parts", None)
        if parts:
            for part in parts:
                root = getattr(part, "root", None)
                text = getattr(root, "text", None) if root is not None else None
                if text:
                    texts.append(text)
        return " ".join(texts)

    async def _stream_from_multiple_agents(
        self,
        agents: List[Tuple[str, str]],
        query: str,
        task: A2ATask,
        event_queue: EventQueue,
        trace_id: Optional[str] = None
    ) -> None:
        """
        Stream from multiple sub-agents in parallel.
        Results are aggregated and streamed to the client with source annotations.

        Args:
            agents: List of (agent_name, agent_url) tuples
            query: The user query
            task: The A2A task
            event_queue: Queue for sending events to client
            trace_id: Optional trace ID for debugging
        """
        logger.info(f"🌊🌊 Parallel streaming from {len(agents)} sub-agents")

        # Send initial status
        await self._safe_enqueue_event(
            event_queue,
            TaskStatusUpdateEvent(
                status=TaskStatus(
                    state=TaskState.working,
                    message=new_agent_text_message(
                        f"Fetching data from {', '.join([name for name, _ in agents])}...",
                        task.context_id,
                        task.id,
                    ),
                ),
                final=False,
                context_id=task.context_id,
                task_id=task.id,
            )
        )

        # Create tasks for parallel execution
        async def stream_single_agent(agent_name: str, agent_url: str) -> Dict[str, any]:
            """Stream from a single agent and collect results"""
            logger.info(f"🔄 Starting stream from {agent_name}")
            httpx_client = httpx.AsyncClient(timeout=httpx.Timeout(300.0))
            accumulated_text = []

            try:
                # Fetch agent card
                resolver = A2ACardResolver(httpx_client=httpx_client, base_url=agent_url)
                agent_card = await resolver.get_agent_card()

                # Override agent card URL
                agent_card.url = agent_url

                # Create A2A client
                client = A2AClient(httpx_client=httpx_client, agent_card=agent_card)

                # Prepare message
                message_payload = {
                    "message": {
                "role": "user",
                "parts": [{"kind": "text", "text": query}],
                "message_id": str(uuid.uuid4()),
                    }
                }

                if trace_id:
                    message_payload["message"]["metadata"] = {"trace_id": trace_id}

                streaming_request = SendStreamingMessageRequest(
                    id=str(uuid.uuid4()),
                    params=MessageSendParams(**message_payload),
                )

                # Stream and collect results
                async for response_wrapper in client.send_message_streaming(streaming_request):
                    response_dict = response_wrapper.model_dump()
                    result_data = response_dict.get('result', {})
                    event_kind = result_data.get('kind', '')

                    # Handle artifact-update events (incremental chunks)
                    if event_kind == 'artifact-update':
                        artifact_data = result_data.get('artifact', {})
                        parts_data = artifact_data.get('parts', [])

                        for part in parts_data:
                            if isinstance(part, dict):
                                text_content = part.get('text', '')
                                if text_content:
                                    accumulated_text.append(text_content)
                                    logger.debug(f"  {agent_name}: collected {len(text_content)} chars")

                    # Handle status-update with completed state (final artifact might be here)
                    elif event_kind == 'status-update':
                        status_data = result_data.get('status', {})
                        state = status_data.get('state', '')

                        if state == 'completed':
                            # Some agents send final artifact in status-update
                            # Try to extract any remaining content
                            logger.debug(f"  {agent_name}: received completed status")

                result_text = ''.join(accumulated_text)
                logger.info(f"✅ {agent_name} completed: {len(result_text)} chars (from {len(accumulated_text)} chunks)")

                return {
                    "agent_name": agent_name,
                    "status": "success",
                    "content": result_text,
                    "error": None
                }

            except Exception as e:
                logger.error(f"❌ Error streaming from {agent_name}: {e}")
                return {
                    "agent_name": agent_name,
                    "status": "error",
                    "content": "",
                    "error": str(e)
                }
            finally:
                await httpx_client.aclose()

        # Execute all streams in parallel
        tasks_list = [stream_single_agent(name, url) for name, url in agents]
        results = await asyncio.gather(*tasks_list, return_exceptions=True)

        # Aggregate and send results
        combined_output = []
        successful_agents = []
        failed_agents = []

        for i, result in enumerate(results):
            if isinstance(result, Exception):
                agent_name = agents[i][0]
                failed_agents.append(agent_name)
                combined_output.append(f"\n## ❌ {agent_name.upper()} Error\n\n{str(result)}\n")
                logger.warning(f"Agent {agent_name} failed with exception: {result}")
            elif result.get("status") == "success":
                agent_name = result["agent_name"]
                content = result.get("content", "")

                if content and content.strip():
                    # Add source annotation with content
                    combined_output.append(f"\n## 📊 {agent_name.upper()} Results\n\n{content}\n")
                    successful_agents.append(agent_name)
                    logger.info(f"Agent {agent_name} returned {len(content)} chars")
                else:
                    # Agent succeeded but returned empty content
                    combined_output.append(f"\n## 📊 {agent_name.upper()} Results\n\n_No results returned_\n")
                    successful_agents.append(f"{agent_name} (empty)")
                    logger.warning(f"Agent {agent_name} completed but returned no content")
            else:
                agent_name = result.get("agent_name", "Unknown")
                error = result.get("error", "Unknown error")
                failed_agents.append(agent_name)
                combined_output.append(f"\n## ❌ {agent_name.upper()} Error\n\n{error}\n")
                logger.warning(f"Agent {agent_name} failed: {error}")

        final_text = "".join(combined_output)

        logger.info(f"📊 Aggregation complete: {len(successful_agents)} successful, {len(failed_agents)} failed")
        logger.info(f"   Success: {', '.join(successful_agents)}")
        if failed_agents:
            logger.info(f"   Failed: {', '.join(failed_agents)}")

        # Generate descriptive title for the artifact
        agent_names = [name for name, _ in agents]
        artifact_name = f"Multi-Agent Results: {', '.join(agent_names)}"
        artifact_description = f"Parallel execution results from {len(agents)} agents: {', '.join(agent_names)}"

        logger.info(f"📦 Sending aggregated results ({len(final_text)} chars total)")

        # Send final aggregated result
        await self._safe_enqueue_event(
            event_queue,
            TaskArtifactUpdateEvent(
                append=False,
                context_id=task.context_id,
                task_id=task.id,
                lastChunk=True,
                artifact=new_text_artifact(
                    name=artifact_name,
                    description=artifact_description,
                    text=final_text,
                ),
            )
        )

        await self._safe_enqueue_event(
            event_queue,
            TaskStatusUpdateEvent(
                status=TaskStatus(state=TaskState.completed),
                final=True,
                context_id=task.context_id,
                task_id=task.id,
            )
        )

        logger.info(f"🎉 Parallel streaming completed from {len(agents)} agents")

    # _clean_json_wrapper() method removed - Frontend now handles JSON parsing
    # to support structured metadata and dynamic form generation

    async def _safe_enqueue_event(self, event_queue: EventQueue, event) -> None:
        """Safely enqueue an event, handling closed queue gracefully."""
        try:
            await event_queue.enqueue_event(event)
        except Exception as e:
            # Check if the error is related to queue being closed
            if "Queue is closed" in str(e) or "QueueEmpty" in str(e):
                logger.warning(f"Queue is closed, cannot enqueue event: {type(event).__name__}")
                # Don't re-raise the exception for closed queue - this is expected during shutdown
            else:
                logger.error(f"Failed to enqueue event {type(event).__name__}: {e}")
                raise

    @override
    async def execute(
        self,
        context: RequestContext,
        event_queue: EventQueue,
    ) -> None:
        # Reset TODO-based execution plan state for new task
        self._execution_plan_emitted = False
        self._execution_plan_artifact_id = None
        self._latest_execution_plan = []

        query = context.get_user_input()
        task = context.current_task
        context_id = context.message.context_id if context.message else None

        if not context.message:
          raise Exception('No message provided')

        if not task:
            task = new_task(context.message)
            if not task:
                raise Exception("Failed to create a new task from the provided message.")
            await self._safe_enqueue_event(event_queue, task)

        # Extract trace_id from A2A context (or generate if root)
        trace_id = extract_trace_id_from_context(context)

        # Enhanced trace_id extraction - check multiple locations
        if not trace_id and context and context.message:
            # Try additional extraction methods for evaluation requests
            logger.debug("🔍 Platform Engineer Executor: No trace_id from extract_trace_id_from_context, checking alternatives")

            # Check if there's metadata in the message
            if hasattr(context.message, 'metadata') and context.message.metadata:
                if isinstance(context.message.metadata, dict):
                    trace_id = context.message.metadata.get('trace_id')
                    if trace_id:
                        logger.info(f"🔍 Platform Engineer Executor: Found trace_id in message.metadata: {trace_id}")

            # Check if there's a params object with metadata
            if not trace_id and hasattr(context, 'params') and context.params:
                if hasattr(context.params, 'metadata') and context.params.metadata:
                    if isinstance(context.params.metadata, dict):
                        trace_id = context.params.metadata.get('trace_id')
                        if trace_id:
                            logger.info(f"🔍 Platform Engineer Executor: Found trace_id in params.metadata: {trace_id}")
        if not trace_id:
            # Platform engineer is the ROOT supervisor - generate trace_id
            # Langfuse requires 32 lowercase hex chars (no dashes)
            trace_id = str(uuid.uuid4()).replace('-', '').lower()
            logger.debug(f"🔍 Platform Engineer Executor: Generated ROOT trace_id: {trace_id}")
        else:
            logger.info(f"🔍 Platform Engineer Executor: Using trace_id from context: {trace_id}")

        # Check for HAX metadata (metadata.hax.clientCapabilities.actions)
        hax_metadata = None
        hax_messages = None
        hax_actions = None
        
        if hasattr(context.message, 'metadata') and context.message.metadata:
            if isinstance(context.message.metadata, dict) and 'hax' in context.message.metadata:
                hax_metadata = context.message.metadata['hax']
                logger.info("🎯 Found HAX metadata in A2A message")
                
                # Extract client capabilities from metadata.hax.clientCapabilities.actions
                client_capabilities = hax_metadata.get('clientCapabilities', {})
                hax_actions = client_capabilities.get('actions', [])
                
                # Extract conversation history from A2A message parts
                # Parts contain the full conversation:
                # - text parts with metadata.role → TextMessage (system, user, assistant)
                # - data parts with mimeType "application/json+hax" → ActionExecutionMessage
                # - data parts with mimeType "application/json+hax-result" → ResultMessage
                a2a_parts = []
                if hasattr(context.message, 'parts') and context.message.parts:
                    for part in context.message.parts:
                        # Convert Part objects to dict format
                        if hasattr(part, 'root'):
                            part_obj = part.root
                            if hasattr(part_obj, 'text'):
                                # TextPart
                                part_dict = {
                                    "kind": "text",
                                    "text": part_obj.text,
                                    "metadata": getattr(part_obj, 'metadata', {}) or {}
                                }
                            elif hasattr(part_obj, 'data'):
                                # DataPart
                                part_dict = {
                                    "kind": "data",
                                    "data": part_obj.data,
                                    "metadata": getattr(part_obj, 'metadata', {}) or {}
                                }
                            else:
                                continue
                            a2a_parts.append(part_dict)
                        elif isinstance(part, dict):
                            a2a_parts.append(part)
                
                logger.info(f"📦 Extracted {len(a2a_parts)} A2A parts from message")
                
                # Convert A2A parts to HAX message format
                hax_messages = a2a_parts_to_hax_messages(a2a_parts)
                thread_id = trace_id  # Use trace_id as thread_id
                
                logger.info(f"📨 HAX messages: {len(hax_messages)} messages (from A2A parts)")
                logger.info(f"🔧 Client capabilities - Available actions: {len(hax_actions)} actions")
                if hax_actions:
                    action_names = [action.get('name') for action in hax_actions]
                    logger.info(f"🎯 Available action names: {action_names}")
                
                # Use HAX streaming if HAX metadata is present
                if hax_metadata:
                    logger.info("🌊 Using HAX streaming mode")
                    
                    # Stream the HAX response
                    async for event in self.agent.stream_hax(hax_messages, hax_actions, thread_id, trace_id):
                        if event.get('type') == 'hax_message':
                            # Convert HAX message to A2A message
                            hax_msg = event['message']
                            logger.info(f"📥 Received HAX message event: type={hax_msg.get('type')}, role={hax_msg.get('role')}")
                            
                            # Create A2A Message
                            # This follows the expected A2A protocol format for HAX messages
                            # Use 'or' to handle None values explicitly set in the dict
                            message_id = hax_msg.get("id") or str(uuid.uuid4())
                            # Map HAX/LangChain role to A2A role: "assistant" -> "agent"
                            hax_role = hax_msg.get("role") or "assistant"
                            role = "agent" if hax_role == "assistant" else hax_role
                            
                            # Create parts based on message type
                            parts = []
                            
                            if hax_msg.get("type") == "TextMessage":
                                content = hax_msg.get("content", "")
                                content_preview = content[:200] if content else "empty"
                                logger.info(f"📝 EXECUTOR_HAX: TextMessage -> TextPart ({len(content)} chars): {content_preview}...")
                                if content:
                                    parts.append(Part(root=TextPart(text=content)))
                            
                            elif hax_msg.get("type") == "ActionExecutionMessage":
                                # Convert action execution to data part
                                # This allows HAX to execute frontend actions
                                action_name = hax_msg.get('name', 'unknown')
                                action_params = hax_msg.get('arguments', {})
                                
                                logger.info(f"🎬 EXECUTOR_HAX: ActionExecutionMessage -> DataPart")
                                logger.info(f"   📋 actionName: {action_name}")
                                logger.info(f"   📋 arguments keys: {list(action_params.keys()) if action_params else 'EMPTY'}")
                                logger.info(f"   📋 arguments: {json.dumps(action_params)[:300] if action_params else 'EMPTY ({})'}")
                                logger.info(f"   ⚠️  ARGUMENTS EMPTY: {not bool(action_params) or action_params == {}}")
                                
                                # Create DataPart with HAX metadata
                                # Format: { kind: "data", metadata: { mimeType: "application/json+hax" }, data: {...} }
                                # Note: Part is a RootModel wrapper, so metadata goes on DataPart
                                data_part = DataPart(
                                    data={
                                        "actionName": action_name,
                                        "parameters": action_params
                                    },
                                    metadata={
                                        "mimeType": "application/json+hax"
                                    }
                                )
                                parts.append(Part(root=data_part))
                                logger.info(f"   ✅ Created DataPart with mimeType=application/json+hax")
                            
                            elif hax_msg.get("type") == "ResultMessage":
                                # Tool results are returned as text
                                result = hax_msg.get("result", "")
                                result_preview = result[:300] if result else "empty"
                                logger.info(f"🔧 EXECUTOR_HAX: ResultMessage -> TextPart ({len(result)} chars)")
                                logger.info(f"   📋 actionName: {hax_msg.get('actionName')}")
                                logger.info(f"   📋 result preview: {result_preview}...")
                                if result:
                                    parts.append(Part(root=TextPart(text=result)))
                            
                            # Skip empty messages
                            if not parts:
                                logger.info(f"⚠️ EXECUTOR_HAX: Skipping empty message: type={hax_msg.get('type')}")
                                continue
                            
                            # Action information is in the data part itself (with mimeType: application/json+hax)
                            # Only track message relationships if needed
                            parent_msg_id = hax_msg.get("parentMessageId")
                            
                            # Build minimal metadata only if there's a parent relationship
                            metadata = None
                            if parent_msg_id:
                                metadata = {
                                    "hax": {
                                        "parentMessageId": parent_msg_id
                                    }
                                }
                                logger.debug(f"   📋 Adding parent relationship: parentMessageId={parent_msg_id}")
                            
                            # Create A2A Message
                            a2a_message = A2AMessage(
                                messageId=message_id,
                                role=role,
                                parts=parts,
                                kind="message",
                                contextId=task.context_id,
                                metadata=metadata
                            )
                            
                            # Log what we're sending
                            logger.info(f"📤 EXECUTOR_HAX: Sending A2A status-update with message")
                            logger.info(f"   📋 messageId: {message_id}")
                            logger.info(f"   📋 role: {role}")
                            logger.info(f"   📋 parts count: {len(parts)}")
                            for pi, p in enumerate(parts):
                                part_root = getattr(p, 'root', None)
                                if hasattr(part_root, 'text'):
                                    logger.info(f"      Part[{pi}]: TextPart ({len(part_root.text)} chars)")
                                elif hasattr(part_root, 'data'):
                                    data = part_root.data
                                    logger.info(f"      Part[{pi}]: DataPart with keys: {list(data.keys()) if isinstance(data, dict) else 'N/A'}")
                                    if isinstance(data, dict) and 'parameters' in data:
                                        params = data.get('parameters', {})
                                        logger.info(f"         📋 actionName: {data.get('actionName')}")
                                        logger.info(f"         📋 parameters keys: {list(params.keys()) if params else 'EMPTY'}")
                                        logger.info(f"         ⚠️  PARAMETERS EMPTY: {not bool(params) or params == {}}")
                            
                            # Send as message event
                            await self._safe_enqueue_event(
                                event_queue,
                                TaskStatusUpdateEvent(
                                    status=TaskStatus(
                                        state=TaskState.working,
                                        message=a2a_message,
                                    ),
                                    final=False,
                                    context_id=task.context_id,
                                    task_id=task.id,
                                )
                            )
                            logger.info(f"   ✅ A2A message sent")
                        
                        elif event.get('is_task_complete'):
                            # Complete the task
                            logger.info("📥 Received task completion event")
                            await self._safe_enqueue_event(
                                event_queue,
                                TaskStatusUpdateEvent(
                                    status=TaskStatus(
                                        state=TaskState.completed,
                                        message=new_agent_text_message(
                                            "Task completed",
                                            task.context_id,
                                            task.id,
                                        ),
                                    ),
                                    final=True,
                                    context_id=task.context_id,
                                    task_id=task.id,
                                )
                            )
                            return
                    
                    # If we reach here, complete the task
                    await self._safe_enqueue_event(
                        event_queue,
                        TaskStatusUpdateEvent(
                            status=TaskStatus(
                                state=TaskState.completed,
                                message=new_agent_text_message(
                                    "HAX processing completed",
                                    task.context_id,
                                    task.id,
                                ),
                            ),
                            final=True,
                            context_id=task.context_id,
                            task_id=task.id,
                        )
                    )
                    return

        # ROUTING STRATEGY: Determine execution path based on routing mode
        # DEEP_AGENT_ENHANCED_ORCHESTRATION: Smart routing + orchestration hints (EXPERIMENTAL)
        # DEEP_AGENT_PARALLEL_ORCHESTRATION: All via Deep Agent with parallel orchestration hints
        # DEEP_AGENT_INTELLIGENT_ROUTING: Intelligent routing (DIRECT/PARALLEL/COMPLEX)
        # DEEP_AGENT_SEQUENTIAL_ORCHESTRATION: All via Deep Agent (original behavior)

        if self.routing_mode == "DEEP_AGENT_ENHANCED_ORCHESTRATION":
            # NEW EXPERIMENTAL MODE: Combines smart routing with orchestration hints
            routing = self._route_query(query)
            logger.info(f"🎯 Routing decision: {routing.type.value} - {routing.reason}")

            # Handle DIRECT streaming (single sub-agent, fast path)
            if routing.type == RoutingType.DIRECT:
                agent_name, agent_url = routing.agents[0]
                logger.info(f"🚀 DIRECT MODE: Streaming from {agent_name} at {agent_url}")
                try:
                    await self._stream_from_sub_agent(agent_url, query, task, event_queue, trace_id)
                    return
                except Exception as e:
                    logger.warning(f"⚠️  Direct streaming failed: {str(e)[:100]}")
                    logger.info("🔄 Falling back to Deep Agent with orchestration hints")
                    # Fall through to Deep Agent WITH orchestration hints (key improvement)

            # Handle PARALLEL streaming (multiple sub-agents)
            elif routing.type == RoutingType.PARALLEL:
                agent_names = [name for name, _ in routing.agents]
                logger.info(f"🌊 PARALLEL MODE: Streaming from {', '.join(agent_names)}")
                try:
                    await self._stream_from_multiple_agents(routing.agents, query, task, event_queue, trace_id)
                    return
                except Exception as e:
                    logger.warning(f"⚠️  Parallel streaming failed: {str(e)[:100]}")
                    logger.info("🔄 Falling back to Deep Agent with orchestration hints")
                    # Fall through to Deep Agent WITH orchestration hints (key improvement)

            # COMPLEX mode OR fallback from DIRECT/PARALLEL failures
            # ADD ORCHESTRATION HINTS (this is the key innovation)
            logger.info("🧠 ENHANCED_ORCHESTRATION: Adding orchestration hints to Deep Agent")

            # Analyze query to provide orchestration hints (logging only - agent.stream() doesn't accept config)
            available_agents = platform_registry.AGENT_ADDRESS_MAPPING
            mentioned_agents = []
            for agent_name, agent_url in available_agents.items():
                if agent_name.lower() in query.lower():
                    mentioned_agents.append(agent_name)

            if mentioned_agents:
                logger.info(f"🤖 Detected agents in query for enhanced orchestration: {mentioned_agents}")
            else:
                logger.info("🤖 No specific agents detected - Deep Agent will determine best orchestration strategy")

            # Continue to Deep Agent execution below (with orchestration hints now added)

        elif self.routing_mode == "DEEP_AGENT_INTELLIGENT_ROUTING":
            routing = self._route_query(query)
            logger.info(f"🎯 Routing decision: {routing.type.value} - {routing.reason}")

            # Handle DIRECT streaming (single sub-agent, fast path)
            if routing.type == RoutingType.DIRECT:
                agent_name, agent_url = routing.agents[0]
                logger.info(f"🚀 DIRECT MODE: Streaming from {agent_name} at {agent_url}")
                try:
                    await self._stream_from_sub_agent(agent_url, query, task, event_queue, trace_id)
                    return
                except Exception as e:
                    logger.warning(f"⚠️  Direct streaming failed: {str(e)[:100]}")
                    logger.info("🔄 Falling back to Deep Agent for intelligent orchestration")
                    # Fall through to Deep Agent (no need to notify user, just continue)

            # Handle PARALLEL streaming (multiple sub-agents)
            elif routing.type == RoutingType.PARALLEL:
                agent_names = [name for name, _ in routing.agents]
                logger.info(f"🌊 PARALLEL MODE: Streaming from {', '.join(agent_names)}")
                try:
                    await self._stream_from_multiple_agents(routing.agents, query, task, event_queue, trace_id)
                    return
                except Exception as e:
                    logger.warning(f"⚠️  Parallel streaming failed: {str(e)[:100]}")
                    logger.info("🔄 Falling back to Deep Agent for intelligent orchestration")
                    # Fall through to Deep Agent (no need to notify user, just continue)

            # COMPLEX mode falls through to Deep Agent naturally

        elif self.routing_mode == "DEEP_AGENT_PARALLEL_ORCHESTRATION":
            # Force all queries through Deep Agent with parallel orchestration hints
            logger.info("🎛️  DEEP_AGENT_PARALLEL_ORCHESTRATION mode: Routing to Deep Agent with parallel orchestration hints")

            # Analyze query to provide orchestration hints in logs
            available_agents = platform_registry.AGENT_ADDRESS_MAPPING
            mentioned_agents = []
            for agent_name, agent_url in available_agents.items():
                if agent_name.lower() in query.lower():
                    mentioned_agents.append(agent_name)

            if mentioned_agents:
                logger.info(f"🤖 Detected agents in query for parallel orchestration: {mentioned_agents}")

        else:  # DEEP_AGENT_ONLY
            logger.info("🎛️  DEEP_AGENT_ONLY mode: All queries via Deep Agent (original behavior)")

        # Track streaming state for proper A2A protocol
        first_artifact_sent = False
        accumulated_content = []
        sub_agent_accumulated_content = []  # Track content from sub-agent artifacts
        sub_agent_sent_datapart = False  # Track if sub-agent sent structured DataPart
        streaming_artifact_id = None  # Shared artifact ID for all streaming chunks

        try:
            # invoke the underlying agent, using streaming results
            # NOTE: Pass task to maintain task ID consistency across sub-agents
            async for event in self.agent.stream(query, context_id, trace_id):
                # Handle direct artifact payloads emitted by agent binding (e.g., write_todos execution plan)
                artifact_payload = event.get('artifact') if isinstance(event, dict) else None
                if artifact_payload:
                    artifact_name = artifact_payload.get('name', 'agent_artifact')
                    artifact_description = artifact_payload.get('description', 'Artifact from Platform Engineer')
                    artifact_text = artifact_payload.get('text', '')

                    artifact = new_text_artifact(
                        name=artifact_name,
                        description=artifact_description,
                        text=artifact_text,
                    )

                    # Track execution plan emission for retry logic / diagnostics
                    if artifact_name in ('execution_plan_update', 'execution_plan_status_update'):
                        self._execution_plan_emitted = True
                        if artifact_name == 'execution_plan_update':
                            self._execution_plan_artifact_id = artifact.artifact_id
                        parsed_plan = self._parse_execution_plan_text(artifact_text)
                        if parsed_plan:
                            self._latest_execution_plan = parsed_plan

                    await self._safe_enqueue_event(
                        event_queue,
                        TaskArtifactUpdateEvent(
                            append=False,
                            context_id=task.context_id,
                            task_id=task.id,
                            lastChunk=False,
                            artifact=artifact,
                        )
                    )
                    first_artifact_sent = True
                    continue

                # Handle typed A2A events - TRANSFORM APPEND FLAG FOR FORWARDED EVENTS
                if isinstance(event, (A2ATaskArtifactUpdateEvent, A2ATaskStatusUpdateEvent)):
                    logger.debug(f"Executor: Processing streamed A2A event: {type(event).__name__}")

                    # Fix forwarded TaskArtifactUpdateEvent to handle append flag correctly
                    if isinstance(event, A2ATaskArtifactUpdateEvent):
                        # Transform the event to use our first_artifact_sent logic
                        use_append = first_artifact_sent
                        if not first_artifact_sent:
                            first_artifact_sent = True
                            logger.debug("📝 Transforming FIRST forwarded artifact (append=False) to create artifact")
                        else:
                            logger.debug("📝 Transforming subsequent forwarded artifact (append=True)")

                        # Create new event with corrected append flag AND CORRECT TASK ID
                        transformed_event = TaskArtifactUpdateEvent(
                            append=use_append,  # First: False (create), subsequent: True (append)
                            context_id=event.context_id,
                            task_id=task.id,  # ✅ Use the ORIGINAL task ID from client, not sub-agent's task ID
                            lastChunk=event.lastChunk,
                            artifact=event.artifact
                        )
                        await self._safe_enqueue_event(event_queue, transformed_event)
                    else:
                        # Forward status events with corrected task ID
                        if isinstance(event, A2ATaskStatusUpdateEvent):
                            # Update the task ID to match the original client task
                            corrected_status_event = TaskStatusUpdateEvent(
                                context_id=event.context_id,
                                task_id=task.id,  # ✅ Use the ORIGINAL task ID from client
                                status=event.status
                            )
                            await self._safe_enqueue_event(event_queue, corrected_status_event)
                        else:
                            # Forward other events unchanged
                            await self._safe_enqueue_event(event_queue, event)
                    continue
                elif isinstance(event, A2AMessage):
                    logger.debug("Executor: Converting A2A Message to TaskStatusUpdateEvent (working)")
                    text_content = ""
                    parts = getattr(event, "parts", None)
                    if parts:
                        texts = []
                        for part in parts:
                            root = getattr(part, "root", None)
                            txt = getattr(root, "text", None) if root is not None else None
                            if txt:
                                texts.append(txt)
                        text_content = " ".join(texts)
                    await self._safe_enqueue_event(
                        event_queue,
                        TaskStatusUpdateEvent(
                            status=TaskStatus(
                                state=TaskState.working,
                                message=new_agent_text_message(
                                    text_content or "(streamed message)",
                                    task.context_id,
                                    task.id,
                                ),
                            ),
                            final=False,
                            context_id=task.context_id,
                            task_id=task.id,
                        )
                    )
                    continue
                elif isinstance(event, A2ATask):
                    logger.debug("Executor: Received A2A Task event; enqueuing.")
                    await self._safe_enqueue_event(event_queue, event)
                    continue

                # Check if this is a custom event from writer() (e.g., sub-agent streaming via artifact-update)
                if isinstance(event, dict) and 'type' in event and event.get('type') == 'artifact-update':
                    # Custom artifact-update event from sub-agent (via writer() in a2a_remote_agent_connect.py)
                    result = event.get('result', {})
                    artifact = result.get('artifact')

                    if artifact:
                        # Extract text length for logging
                        parts = artifact.get('parts', [])
                        text_len = sum(len(p.get('text', '')) for p in parts if isinstance(p, dict))

                        logger.debug(f"🎯 Platform Engineer: Forwarding artifact-update from sub-agent ({text_len} chars)")

                        # Accumulate sub-agent content for final result
                        artifact_name = artifact.get('name', 'streaming_result')
                        logger.debug(f"🔍 Processing artifact: name={artifact_name}, parts_count={len(parts)}")
                        if artifact_name in ['streaming_result', 'partial_result', 'final_result', 'complete_result']:
                            for p in parts:
                                if isinstance(p, dict):
                                    logger.debug(f"🔍 Part keys: {list(p.keys())}")
                                    # Handle both TextPart and DataPart
                                    if p.get('text'):
                                        sub_agent_accumulated_content.append(p.get('text'))
                                        logger.debug(f"📝 Accumulated sub-agent TextPart: {len(p.get('text'))} chars")
                                    elif p.get('data'):
                                        # DataPart with structured data - store as JSON string
                                        json_str = json.dumps(p.get('data'))
                                        sub_agent_accumulated_content.append(json_str)
                                        sub_agent_sent_datapart = True  # Mark that sub-agent sent structured data
                                        logger.info(f"📝 Accumulated sub-agent DataPart: {len(json_str)} chars - MARKING sub_agent_sent_datapart=True")

                                        # CRITICAL: Clear supervisor's accumulated content - we ONLY want the sub-agent's DataPart
                                        # The supervisor may have already streamed partial text before we received the DataPart
                                        if accumulated_content:
                                            logger.info(f"🗑️ CLEARING {len(accumulated_content)} supervisor content chunks - using ONLY sub-agent DataPart")
                                            accumulated_content.clear()
                                    else:
                                        logger.warning(f"⚠️ Part has neither 'text' nor 'data' key: {p}")

                        # Convert dict to proper Artifact object - preserve both TextPart and DataPart
                        # Note: Artifact, TextPart, DataPart, Part are already imported at top of file
                        artifact_parts = []
                        for p in parts:
                            if isinstance(p, dict):
                                if p.get('text'):
                                    artifact_parts.append(Part(root=TextPart(text=p.get('text'))))
                                elif p.get('data'):
                                    artifact_parts.append(Part(root=DataPart(data=p.get('data'))))
                                    logger.info(f"📦 Forwarding DataPart to client")

                        artifact_obj = Artifact(
                            artifactId=artifact.get('artifactId'),
                            name=artifact_name,
                            description=artifact.get('description', 'Streaming from sub-agent'),
                            parts=artifact_parts
                        )

                        # Use first_artifact_sent logic for append flag
                        use_append = first_artifact_sent
                        if not first_artifact_sent:
                            first_artifact_sent = True
                            logger.debug("📝 First sub-agent artifact chunk (append=False)")

                        await self._safe_enqueue_event(
                            event_queue,
                            TaskArtifactUpdateEvent(
                                append=use_append,
                                context_id=task.context_id,
                                task_id=task.id,
                                lastChunk=result.get('lastChunk', False),
                                artifact=artifact_obj,
                            )
                        )
                    continue

                # Normalize content to string (handle cases where AWS Bedrock returns list)
                # This is due to AWS Bedrock having a different format for the content for streaming compared to Azure OpenAI.
                content = event.get('content', '')
                if isinstance(content, list):
                    # If content is a list (AWS Bedrock), extract text from content blocks
                    text_parts = []
                    for item in content:
                        if isinstance(item, dict):
                            # Extract text from Bedrock content block: {"type": "text", "text": "..."}
                            text_parts.append(item.get('text', ''))
                        elif isinstance(item, str):
                            text_parts.append(item)
                        else:
                            text_parts.append(str(item))
                    content = ''.join(text_parts)
                elif not isinstance(content, str):
                    content = str(content) if content else ''

                logger.info(f"🔍 EXECUTOR: Received event with is_task_complete={event.get('is_task_complete')}, require_user_input={event.get('require_user_input')}")

                if event['is_task_complete']:
                    await self._ensure_execution_plan_completed(event_queue, task)
                    logger.info("✅ EXECUTOR: Task complete event received! Enqueuing FINAL_RESULT artifact.")

                    # Send final artifact with all accumulated content for non-streaming clients
                    # Content selection strategy (PRIORITY ORDER):
                    # 1. If sub-agent sent DataPart: Use sub-agent's DataPart (has structured data like JarvisResponse)
                    # 2. If ENABLE_STRUCTURED_OUTPUT=True: Use supervisor's structured response (PlatformEngineerResponse)
                    # 3. Otherwise: Use sub-agent's content (backward compatible)

                    require_user_input = event.get('require_user_input', False)

                    if sub_agent_sent_datapart and sub_agent_accumulated_content:
                        # Sub-agent sent structured DataPart - use it directly (highest priority)
                        final_content = ''.join(sub_agent_accumulated_content)
                        logger.info(f"📦 Using sub-agent DataPart for final_result ({len(final_content)} chars) - sub_agent_sent_datapart=True")
                    elif ENABLE_STRUCTURED_OUTPUT and accumulated_content:
                        # Structured output enabled - use supervisor's accumulated content
                        final_content = ''.join(accumulated_content)
                        logger.info(f"📝 Using supervisor accumulated content for final_result ({len(final_content)} chars) - structured output enabled")
                    elif sub_agent_accumulated_content:
                        # Fallback to sub-agent content
                        final_content = ''.join(sub_agent_accumulated_content)
                        logger.info(f"📝 Using sub-agent accumulated content for final_result ({len(final_content)} chars)")
                    elif accumulated_content:
                        # Fallback to supervisor content
                        final_content = ''.join(accumulated_content)
                        logger.info(f"📝 Using supervisor accumulated content for final_result ({len(final_content)} chars) - fallback")
                    else:
                        # Final fallback to current event content
                        final_content = content
                        logger.info(f"📝 Using current event content for final_result ({len(final_content)} chars)")

                    # Choose artifact format based on ENABLE_STRUCTURED_OUTPUT feature flag
                    artifact = None

                    if ENABLE_STRUCTURED_OUTPUT:
                        # Try to detect and use DataPart for structured responses
                        try:
                            # Try to parse as JSON
                            response_data = json.loads(final_content)

                            # Validate against PlatformEngineerResponse schema
                            response_obj = PlatformEngineerResponse.model_validate(response_data)

                            # Success! Use DataPart for structured response
                            logger.info(f"✅ Detected PlatformEngineerResponse schema - using DataPart")
                            artifact = new_data_artifact(
                                name='final_result',
                                description='Structured result from Platform Engineer (PlatformEngineerResponse schema)',
                                data=response_data,
                            )
                        except (json.JSONDecodeError, ValueError, Exception) as e:
                            # Not valid JSON or doesn't match schema - fall back to TextPart
                            logger.info(f"ℹ️ Response is not structured JSON (using TextPart fallback): {type(e).__name__}")
                            artifact = new_text_artifact(
                                name='final_result',
                                description='Complete result from Platform Engineer.',
                                text=final_content,
                            )
                    else:
                        # Feature flag disabled: Always use TextPart (backward compatible)
                        logger.debug(f"ℹ️ Using TextPart for final_result (ENABLE_STRUCTURED_OUTPUT=false)")
                        artifact = new_text_artifact(
                            name='final_result',
                            description='Complete result from Platform Engineer.',
                            text=final_content,
                        )

                    await self._safe_enqueue_event(
                        event_queue,
                        TaskArtifactUpdateEvent(
                            append=False,  # Final artifact always creates new artifact
                            context_id=task.context_id,
                            task_id=task.id,
                            last_chunk=True,
                            artifact=artifact,
                        )
                    )
                    await self._safe_enqueue_event(
                        event_queue,
                        TaskStatusUpdateEvent(
                            status=TaskStatus(state=TaskState.completed),
                            final=True,
                            context_id=task.context_id,
                            task_id=task.id,
                        )
                    )
                    logger.info(f"Task {task.id} marked as completed with {len(final_content)} chars total.")
                elif event['require_user_input']:
                    logger.info("User input required event received. Enqueuing TaskStatusUpdateEvent with input_required state.")
                    await self._safe_enqueue_event(
                        event_queue,
                        TaskStatusUpdateEvent(
                            status=TaskStatus(
                                state=TaskState.input_required,
                                message=new_agent_text_message(
                                    content,
                                    task.context_id,
                                    task.id,
                                ),
                            ),
                            final=True,
                            context_id=task.context_id,
                            task_id=task.id,
                        )
                    )
                    logger.info(f"Task {task.id} requires user input.")
                else:
                    # This is a streaming chunk - forward it immediately to the client!
                    logger.debug(f"🔍 Processing streaming chunk: has_content={bool(content)}, content_length={len(content) if content else 0}")
                    if content:  # Only send artifacts with actual content
                       # Check if this is a tool notification (both metadata-based and content-based)
                       is_tool_notification = (
                           # Metadata-based tool notifications (from tool_call/tool_result events)
                           'tool_call' in event or 'tool_result' in event or
                           # Content-based tool notifications (from streamed text)
                           '🔍 Querying ' in content or
                           '🔍 Checking ' in content or
                           '🔧 Calling ' in content or
                           ('✅ ' in content and 'completed' in content.lower()) or
                           content.strip().startswith('🔍') or
                           content.strip().startswith('🔧') or
                           (content.strip().startswith('✅') and 'completed' in content.lower())
                       )

                       # Accumulate non-notification content for final UI response
                       # Streaming artifacts are for real-time display, final response for clean UI display
                       # CRITICAL: If sub-agent sent DataPart, DON'T accumulate supervisor's streaming text
                       # We want ONLY the sub-agent's structured response, not the supervisor's rewrite
                       if not is_tool_notification:
                           if not sub_agent_sent_datapart:
                               accumulated_content.append(content)
                               logger.debug(f"📝 Added content to final response accumulator: {content[:50]}...")
                           else:
                               logger.info(f"⏭️ SKIPPING supervisor content - sub-agent sent DataPart (sub_agent_sent_datapart=True): {content[:50]}...")
                       else:
                           logger.debug(f"🔧 Skipping tool notification from final response: {content.strip()}")

                       # A2A protocol: first artifact must have append=False, subsequent use append=True
                       use_append = first_artifact_sent
                       logger.debug(f"🔍 first_artifact_sent={first_artifact_sent}, use_append={use_append}")

                       artifact_name = 'streaming_result'
                       artifact_description = 'Streaming result from Platform Engineer'

                       if is_tool_notification:
                           if 'tool_call' in event:
                               tool_info = event['tool_call']
                               artifact_name = 'tool_notification_start'
                               artifact_description = f'Tool call started: {tool_info.get("name", "unknown")}'
                               logger.debug(f"🔧 Tool call notification: {tool_info}")
                           elif 'tool_result' in event:
                               tool_info = event['tool_result']
                               artifact_name = 'tool_notification_end'
                               artifact_description = f'Tool call completed: {tool_info.get("name", "unknown")}'
                               logger.debug(f"✅ Tool result notification: {tool_info}")
                           else:
                              # Content-based tool notification
                              if ('✅' in content and 'completed' in content.lower()) or (content.strip().startswith('✅') and 'completed' in content.lower()):
                                  artifact_name = 'tool_notification_end'
                                  artifact_description = 'Tool operation completed'
                                  logger.debug(f"✅ Tool completion notification: {content.strip()}")
                              else:
                                  # Assume it's a start notification (🔍 Querying, 🔍 Checking, 🔧 Calling)
                                  artifact_name = 'tool_notification_start'
                                  artifact_description = 'Tool operation started'
                                  logger.debug(f"🔍 Tool start notification: {content.strip()}")

                       # Create shared artifact ID once for all streaming chunks
                       if is_tool_notification:
                           # Tool notifications always get their own artifact IDs
                           artifact = new_text_artifact(
                               name=artifact_name,
                               description=artifact_description,
                               text=content,
                           )
                           use_append = False
                           logger.debug(f"📝 Creating separate tool notification artifact: {artifact.artifact_id}")
                       elif streaming_artifact_id is None:
                           # First regular content chunk - create new artifact with unique ID
                           artifact = new_text_artifact(
                               name=artifact_name,
                               description=artifact_description,
                               text=content,
                           )
                           streaming_artifact_id = artifact.artifact_id  # Save for subsequent chunks
                           first_artifact_sent = True
                           use_append = False
                           logger.info(f"📝 Sending FIRST streaming artifact (append=False) with ID: {streaming_artifact_id}")
                       else:
                           # Subsequent regular content chunks - reuse the same artifact ID
                           artifact = new_text_artifact(
                               name=artifact_name,
                               description=artifact_description,
                               text=content,
                           )
                           artifact.artifact_id = streaming_artifact_id  # Use the same ID for regular chunks
                           use_append = True
                           logger.debug(f"📝 Appending streaming chunk (append=True) to artifact: {streaming_artifact_id}")

                       # Forward chunk immediately to client (STREAMING!)
                       await self._safe_enqueue_event(
                           event_queue,
                           TaskArtifactUpdateEvent(
                               append=use_append,
                               context_id=task.context_id,
                               task_id=task.id,
                               last_chunk=False,  # Not the last chunk, more are coming
                               artifact=artifact,
                           )
                       )
                       logger.debug(f"✅ Streamed chunk to A2A client: {content[:50]}...")

                       # Skip status updates for ALL streaming content to eliminate duplicates
                       # Artifacts already provide the content, status updates are redundant during streaming
                       logger.debug("Skipping status update for streaming content to avoid duplication - artifacts provide the content")

            # If we exit the stream loop without receiving 'is_task_complete', send accumulated content
            # BUT: If require_user_input=True, the task IS complete (just waiting for input) - don't send partial_result
            logger.info(f"🔍 EXECUTOR: Stream loop exited. Last event is_task_complete={event.get('is_task_complete', False) if event else 'N/A'}, require_user_input={event.get('require_user_input', False) if event else 'N/A'}")

            # Skip partial_result if task is waiting for user input (task is effectively complete)
            if event and event.get('require_user_input', False):
                logger.info("✅ EXECUTOR: Task is waiting for user input (require_user_input=True) - NOT sending partial_result")
                return

            if (accumulated_content or sub_agent_accumulated_content) and not event.get('is_task_complete', False):
                await self._ensure_execution_plan_completed(event_queue, task)
                logger.warning("❌ EXECUTOR: Stream ended WITHOUT is_task_complete=True, sending PARTIAL_RESULT (THIS IS THE BUG!)")

                # Content selection strategy (PRIORITY ORDER):
                # 1. If sub-agent sent DataPart: Use sub-agent's DataPart (has structured data like JarvisResponse)
                # 2. If ENABLE_STRUCTURED_OUTPUT=True: Use supervisor's structured response (PlatformEngineerResponse)
                # 3. Otherwise: Use sub-agent's content (backward compatible)

                require_user_input = event.get('require_user_input', False)

                if sub_agent_sent_datapart and sub_agent_accumulated_content:
                    # Sub-agent sent structured DataPart - use it directly (highest priority)
                    final_content = ''.join(sub_agent_accumulated_content)
                    logger.info(f"📦 Using sub-agent DataPart for partial_result ({len(final_content)} chars) - sub_agent_sent_datapart=True")
                elif ENABLE_STRUCTURED_OUTPUT and accumulated_content:
                    # Structured output enabled - use supervisor's accumulated content
                    final_content = ''.join(accumulated_content)
                    logger.info(f"📝 Using supervisor accumulated content for partial_result ({len(final_content)} chars) - structured output enabled")
                elif sub_agent_accumulated_content:
                    # Fallback to sub-agent content
                    final_content = ''.join(sub_agent_accumulated_content)
                    logger.info(f"📝 Using sub-agent accumulated content for partial_result ({len(final_content)} chars)")
                else:
                    # Final fallback to supervisor content
                    final_content = ''.join(accumulated_content)
                    logger.info(f"📝 Using supervisor accumulated content for partial_result ({len(final_content)} chars) - fallback")

                # Choose artifact format based on ENABLE_STRUCTURED_OUTPUT feature flag (same as final_result)
                artifact = None

                if ENABLE_STRUCTURED_OUTPUT:
                    # Try to detect and use DataPart for structured responses
                    try:
                        # Try to parse as JSON
                        response_data = json.loads(final_content)

                        # Validate against PlatformEngineerResponse schema
                        response_obj = PlatformEngineerResponse.model_validate(response_data)

                        # Success! Use DataPart for structured response
                        logger.info(f"✅ Detected PlatformEngineerResponse schema in partial_result - using DataPart")
                        artifact = new_data_artifact(
                            name='partial_result',
                            description='Structured result from Platform Engineer (PlatformEngineerResponse schema, requires user input)',
                            data=response_data,
                        )
                    except (json.JSONDecodeError, ValueError, Exception) as e:
                        # Not valid JSON or doesn't match schema - fall back to TextPart
                        logger.info(f"ℹ️ partial_result is not structured JSON (using TextPart fallback): {type(e).__name__}")
                        artifact = new_text_artifact(
                            name='partial_result',
                            description='Partial result from Platform Engineer (stream ended)',
                            text=final_content,
                        )
                else:
                    # Feature flag disabled: Always use TextPart (backward compatible)
                    logger.debug(f"ℹ️ Using TextPart for partial_result (ENABLE_STRUCTURED_OUTPUT=false)")
                    artifact = new_text_artifact(
                        name='partial_result',
                        description='Partial result from Platform Engineer (stream ended)',
                        text=final_content,
                    )

                await self._safe_enqueue_event(
                    event_queue,
                    TaskArtifactUpdateEvent(
                        append=False,
                        context_id=task.context_id,
                        task_id=task.id,
                        last_chunk=True,
                        artifact=artifact,
                    )
                )
                await self._safe_enqueue_event(
                    event_queue,
                    TaskStatusUpdateEvent(
                        status=TaskStatus(state=TaskState.completed),
                        final=True,
                        context_id=task.context_id,
                        task_id=task.id,
                    )
                )
                logger.info(f"Task {task.id} marked as completed with {len(final_content)} chars total.")

        except Exception as e:
            logger.error(f"Error during agent execution: {e}")
            # Try to enqueue a failure status if the queue is still open
            try:
                await self._safe_enqueue_event(
                    event_queue,
                    TaskStatusUpdateEvent(
                        status=TaskStatus(
                            state=TaskState.failed,
                            message=new_agent_text_message(
                                f"Agent execution failed: {str(e)}",
                                task.context_id,
                                task.id,
                            ),
                        ),
                        final=True,
                        context_id=task.context_id,
                        task_id=task.id,
                    )
                )
            except Exception as enqueue_error:
                logger.error(f"Failed to enqueue error status: {enqueue_error}")
            raise

    def _parse_execution_plan_text(self, text: str) -> list[dict[str, str]]:
        if not text:
            return []

        todos: list[dict[str, str]] = []
        emoji_to_status = {
            '🔄': 'in_progress',
            '⏸️': 'pending',
            '✅': 'completed',
        }

        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith('-') or line.startswith('*'):
                content_part = line[1:].strip()
            else:
                content_part = line
            if not content_part:
                continue
            emoji = content_part[0]
            if emoji not in emoji_to_status:
                continue
            status = emoji_to_status[emoji]
            content = content_part[1:].strip()
            if content:
                todos.append({'status': status, 'content': content})

        if todos:
            return todos

        if 'todo list to' in text:
            start = text.find('[')
            end = text.rfind(']')
            if start != -1 and end != -1 and end > start:
                snippet = text[start:end + 1]
                try:
                    parsed = ast.literal_eval(snippet)
                    if isinstance(parsed, list):
                        normalized = []
                        for item in parsed:
                            if isinstance(item, dict):
                                status = (item.get('status') or '').lower()
                                content = item.get('content') or item.get('task') or ''
                                if status and content:
                                    normalized.append({'status': status, 'content': content})
                        if normalized:
                            return normalized
                except (ValueError, SyntaxError):
                    pass
        return []

    def _format_execution_plan_text(self, todos: list[dict[str, str]], label: str = 'final') -> str:
        if not todos:
            return ''
        status_to_emoji = {
            'in_progress': '🔄',
            'pending': '⏸️',
            'completed': '✅',
        }
        heading = '📋 **Execution Plan (final)**' if label == 'final' else '📋 **Execution Plan**'
        lines = [heading, '']
        for item in todos:
            status = item.get('status', 'pending')
            content = item.get('content', '')
            emoji = status_to_emoji.get(status, '•')
            lines.append(f'- {emoji} {content}')
        return '\n'.join(lines)

    async def _ensure_execution_plan_completed(self, event_queue: EventQueue, task: Any) -> None:
        if not self._execution_plan_emitted or not self._latest_execution_plan:
            return

        if all(item.get('status') == 'completed' for item in self._latest_execution_plan):
            return

        completed_plan = [
            {'status': 'completed', 'content': item.get('content', '')}
            for item in self._latest_execution_plan
        ]
        formatted_text = self._format_execution_plan_text(completed_plan, label='final')
        artifact = new_text_artifact(
            name='execution_plan_status_update',
            description='TODO progress update',
            text=formatted_text,
        )
        context_id = getattr(task, 'context_id', None)
        task_id = getattr(task, 'id', None)
        await self._safe_enqueue_event(
            event_queue,
            TaskArtifactUpdateEvent(
                append=False,
                context_id=context_id,
                task_id=task_id,
                lastChunk=False,
                artifact=artifact,
            )
        )
        self._latest_execution_plan = completed_plan

    @override
    async def cancel(
        self, context: RequestContext, event_queue: EventQueue
    ) -> None:
        """
        Handle task cancellation.

        Sends a cancellation status update to the client and logs the cancellation.
        Note: Currently doesn't stop in-flight LangGraph execution, but prevents
        further streaming and notifies the client properly.
        """
        logger.info("Platform Engineer Agent: Task cancellation requested")

        task = context.current_task
        if task:
            await event_queue.enqueue_event(
                TaskStatusUpdateEvent(
                    status=TaskStatus(state=TaskState.canceled),
                    final=True,
                    context_id=task.context_id,
                    task_id=task.id,
                )
            )
            logger.info(f"Task {task.id} cancelled successfully")
        else:
            logger.warning("Cancellation requested but no current task found")
