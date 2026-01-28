# Copyright 2025 CNOE Contributors
# SPDX-License-Identifier: Apache-2.0

import logging
import uuid
import os
import threading
import asyncio
import time
import httpx
import traceback
import json
from typing import List, Dict, Any
from langchain_core.messages import AIMessage
from langchain_core.tools import BaseTool
from langgraph.graph.state import CompiledStateGraph
from langgraph.checkpoint.memory import InMemorySaver
from cnoe_agent_utils import LLMFactory
from langchain_mcp_adapters.client import MultiServerMCPClient
from typing import Optional, Dict, Any, List


from ai_platform_engineering.multi_agents.platform_engineer import platform_registry
from ai_platform_engineering.multi_agents.platform_engineer.prompts import agent_prompts, generate_system_prompt
from ai_platform_engineering.multi_agents.platform_engineer.response_format import PlatformEngineerResponse
from ai_platform_engineering.multi_agents.platform_engineer.models import Action
from ai_platform_engineering.multi_agents.tools import (
    reflect_on_output,
    format_markdown,
    fetch_url,
    get_current_date,
    write_workspace_file,
    read_workspace_file,
    list_workspace_files,
    clear_workspace,
    # Command-line tools
    git,        # git("git clone https://...", cwd=...)
    curl,       # curl("curl -s https://...")
    wget,       # wget("wget -O file.txt https://...")
    grep,       # grep("grep -r pattern .")
    glob_find,  # glob_find("**/*.py")
    # Data processing tools
    jq,         # jq("jq '.items[].name' data.json")
    yq,         # yq("yq '.spec.replicas' deployment.yaml")
    # File I/O tools
    read_file,   # read_file("/tmp/data.json")
    write_file,  # write_file("/tmp/out.json", content)
    append_file, # append_file("/tmp/log.txt", "entry\n")
    list_files,  # list_files("/tmp/repo", pattern="*.yaml")
)
from deepagents import async_create_deep_agent

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# RAG Configuration
ENABLE_RAG = os.getenv("ENABLE_RAG", "false").lower() in ("true", "1", "yes")
RAG_SERVER_URL = os.getenv("RAG_SERVER_URL", "http://localhost:9446").strip("/")
RAG_CONNECTIVITY_RETRIES = 5
RAG_CONNECTIVITY_WAIT_SECONDS = 10


class DynamicTool(BaseTool):
    """Dynamically created tool from a HAX Action"""

    action: Action = None
    schema: Dict = None

    def __init__(self, action: Action):
        schema = json.loads(action.jsonSchema)
        logger.info(f"🔧 DYNAMIC_TOOL: Creating tool '{action.name}'")
        logger.info(f"   📋 Schema keys: {list(schema.get('properties', {}).keys()) if isinstance(schema, dict) else 'N/A'}")
        logger.debug(f"   📋 Full schema: {json.dumps(schema)[:500]}")
        super().__init__(
            name=action.name,
            description=action.description,
            args_schema=schema,
            return_direct=False,
        )
        self.action = action
        self.schema = schema

    def _run(self, **kwargs):
        """Execute the tool and return its result."""
        logger.info(f"🎬 DYNAMIC_TOOL: '{self.name}' executing")
        logger.info(f"   📋 Received kwargs keys: {list(kwargs.keys()) if kwargs else 'EMPTY'}")
        logger.info(f"   📋 Received kwargs: {json.dumps(kwargs)[:500] if kwargs else 'EMPTY ({})'}")
        logger.info(f"   ⚠️  KWARGS EMPTY: {not bool(kwargs) or kwargs == {}}")
        
        tool_result = json.dumps(kwargs)  # Return raw args as JSON for tool message
        
        logger.info(f"   📤 Returning result: {tool_result[:300]}...")
        logger.info(f"   📤 Result length: {len(tool_result)} chars")
        
        # This result becomes a ToolMessage which gets converted to ResultMessage in HAX
        # If kwargs is empty here but result has data later, there's a streaming issue
        return tool_result

    def _return_direct(self) -> bool:
        return False

    async def _arun(self, **kwargs):
        logger.info(f"🎬 DYNAMIC_TOOL: '{self.name}' async executing with kwargs: {list(kwargs.keys()) if kwargs else 'EMPTY'}")
        return self._run(**kwargs)

class AIPlatformEngineerMAS:
  def __init__(self):
    # Use existing platform_registry and enable dynamic monitoring
    platform_registry.enable_dynamic_monitoring(on_change_callback=self._on_agents_changed)

    # Thread safety for graph access
    self._graph_lock = threading.RLock()
    self._graph = None
    self._graph_generation = 0  # Track graph version for debugging

    # RAG-related instance variables
    self.rag_enabled = ENABLE_RAG # if the server is not reachable, this will be set to False
    self.rag_config: Optional[Dict[str, Any]] = None # the rag config returned from the server
    self.rag_config_timestamp: Optional[float] = None # the timestamp of the last time the rag config was fetched
    self.rag_mcp_client: Optional[MultiServerMCPClient] = None # the mcp client for the rag server
    self.rag_tools: List[Any] = [] # the MCP tools returned from the rag server, loaded at startup

    # Build initial graph
    self._build_graph()

    logger.info(f"AIPlatformEngineerMAS initialized with {len(platform_registry.agents)} agents")
    if self.rag_enabled:
      logger.info(f"✅📚 RAG is ENABLED - will attempt to connect to {RAG_SERVER_URL}")
    else:
      logger.info("❌📚 RAG is DISABLED")

  def convert_actions_to_tools(self, actions: List[Action]) -> List[BaseTool]:
    """Convert Action objects to LangChain tools"""
    if not actions:
      logger.info("No actions to convert to tools")
      return []
    logger.info(
      f"Converting {len(actions)} actions to tools: {[a.name for a in actions]}"
    )
    tools = [DynamicTool(action) for action in actions]
    logger.info(f"Created tools: {[t.name for t in tools]}")
    return tools

  def get_graph(self) -> CompiledStateGraph:
    """
    Returns the current compiled LangGraph instance.
    Thread-safe access to the graph.

    Returns:
        CompiledStateGraph: The current compiled LangGraph instance.
    """
    with self._graph_lock:
      return self._graph

  def _on_agents_changed(self):
    """Callback triggered when agent registry detects changes."""
    logger.info("Agent registry change detected, rebuilding graph...")
    self._rebuild_graph()

  def _rebuild_graph(self) -> bool:
    """
    Rebuild the graph with current agents from registry.

    Returns:
        bool: True if graph was rebuilt successfully
    """
    try:
      with self._graph_lock:
        old_generation = self._graph_generation
        self._build_graph()
        logger.info(f"Graph successfully rebuilt (generation {old_generation} → {self._graph_generation})")
        return True
    except Exception as e:
      logger.error(f"Failed to rebuild graph: {e}")
      return False

  def force_refresh_agents(self) -> bool:
    """
    Force immediate refresh of agent connectivity and rebuild graph if needed.

    Returns:
        bool: True if changes were detected and graph was rebuilt
    """
    logger.info("Force refresh requested")
    return platform_registry.force_refresh()

  def get_status(self) -> dict:
    """Get current status for monitoring/debugging."""
    with self._graph_lock:
      status = {
        "graph_generation": self._graph_generation,
        "registry_status": platform_registry.get_registry_status()
      }
      if self.rag_enabled:
        status["rag_enabled"] = True
        status["rag_connected"] = self.rag_config is not None
        status["rag_config_age_seconds"] = (
          time.time() - self.rag_config_timestamp
          if self.rag_config_timestamp else None
        )
      else:
        status["rag_enabled"] = False
      return status

  async def _load_rag_tools(self) -> List[Any]:
    """
    Load RAG MCP tools from the server.
    Returns list of tools or empty list if unavailable.
    """
    if not self.rag_enabled or self.rag_config is None:
      return []

    try:
      # Initialize MCP client if not already done
      if self.rag_mcp_client is None:
        logger.info(f"Initializing RAG MCP client for {RAG_SERVER_URL}/mcp")
        self.rag_mcp_client = MultiServerMCPClient({
          "rag": {
            "url": f"{RAG_SERVER_URL}/mcp",
            "transport": "streamable_http",
          }
        })

      # Fetch tools from MCP server
      logger.info("Loading RAG tools from MCP server...")
      tools = await self.rag_mcp_client.get_tools()
      logger.info(f"✅ Loaded {len(tools)} RAG tools: {[t.name for t in tools]}")
      return tools

    except Exception as e:
      logger.error(f"Error loading RAG tools: {e}")
      logger.error(traceback.format_exc())
      return []


  def _build_graph(self, additional_tools: List[BaseTool] = None) -> None:
    """
    Internal method to construct and compile a DeepAgents graph with current agents.
    Updates self._graph and increments generation counter.
    
    Args:
        additional_tools: Optional list of additional tools to include in the graph
    """
    logger.debug(f"Building deep agent (generation {self._graph_generation + 1})...")

    base_model = LLMFactory().get_llm()

    # Dynamically generate system prompt and subagents from current registry
    current_agents = platform_registry.agents

    # Do RAG connectivity check and initial tool loading synchronously at startup
    if self.rag_enabled and self.rag_config is None:
        logger.info("Performing initial RAG setup...")
        try:
            # Use httpx synchronous client for connectivity check
            logger.info(f"Checking RAG server connectivity at {RAG_SERVER_URL}...")

            for attempt in range(1, RAG_CONNECTIVITY_RETRIES + 1):
                try:
                    with httpx.Client() as client:
                        response = client.get(f"{RAG_SERVER_URL}/healthz", timeout=5.0)
                        if response.status_code == 200:
                            logger.info(f"✅ RAG server connected successfully on attempt {attempt}")

                            # Fetch initial config synchronously
                            data = response.json()
                            self.rag_config = data.get("config", {})
                            self.rag_config_timestamp = time.time()

                            logger.info(f"RAG Server returned config: {self.rag_config}")

                            # Load MCP tools using a thread pool to avoid event loop conflicts
                            try:
                                import concurrent.futures
                                logger.info("Loading RAG MCP tools...")

                                # Run async code in a separate thread with its own event loop
                                with concurrent.futures.ThreadPoolExecutor() as executor:
                                    future = executor.submit(asyncio.run, self._load_rag_tools())
                                    self.rag_tools = future.result(timeout=10)

                                if self.rag_tools:
                                    logger.info(f"✅📚 Loaded {len(self.rag_tools)} RAG tools at startup")
                                    logger.info(f"📋 RAG tool names: {[t.name for t in self.rag_tools]}")
                                else:
                                    logger.warning("No RAG tools loaded (empty list returned)")
                            except Exception as e:
                                logger.error(f"Failed to load RAG tools: {e}")
                                import traceback
                                logger.error(traceback.format_exc())
                                self.rag_tools = []

                            break
                        else:
                            logger.warning(f"⚠️  RAG server returned status {response.status_code} on attempt {attempt}")
                except Exception as e:
                    logger.warning(f"❌ RAG server connection attempt {attempt} failed: {e}")

                # Wait with countdown if not last attempt
                if attempt < RAG_CONNECTIVITY_RETRIES:
                    logger.info(f"Retrying in {RAG_CONNECTIVITY_WAIT_SECONDS} seconds... ({attempt}/{RAG_CONNECTIVITY_RETRIES})")
                    for countdown in range(RAG_CONNECTIVITY_WAIT_SECONDS, 0, -1):
                        logger.info(f"  ⏳ {countdown}...")
                        time.sleep(1)

            # If still not connected, disable RAG
            if self.rag_config is None:
                logger.error(f"❌ Failed to connect to RAG server after {RAG_CONNECTIVITY_RETRIES} attempts. RAG disabled.")
                self.rag_enabled = False

        except Exception as e:
            logger.error(f"Error during RAG setup: {e}")
            self.rag_enabled = False

    system_prompt = generate_system_prompt(current_agents, self.rag_config)

    logger.info(f"📝 Generated system prompt: {len(system_prompt)} chars")

    # Get fresh tools from registry (for tool notifications and visibility)
    all_agents = platform_registry.get_all_agents()

    # Add utility tools: reflection, markdown, URL, date, workspace, and command-line tools
    all_tools = all_agents + [
        reflect_on_output,
        format_markdown,
        fetch_url,
        get_current_date,
        write_workspace_file,
        read_workspace_file,
        list_workspace_files,
        clear_workspace,
        # Command-line tools for clone→grep→glob workflows
        git,        # git("git clone https://...", cwd=...)
        curl,       # curl("curl -s https://...")
        wget,       # wget("wget -O file.txt https://...")
        grep,       # grep("grep -r pattern .")
        glob_find,  # glob_find("**/*.py")
        # Data processing tools
        jq,         # jq("jq '.items[].name' data.json")
        yq,         # yq("yq '.spec.replicas' deployment.yaml")
        # File I/O tools
        read_file,   # read_file("/tmp/data.json")
        write_file,  # write_file("/tmp/out.json", content)
        append_file, # append_file("/tmp/log.txt", "entry\n")
        list_files,  # list_files("/tmp/repo", pattern="*.yaml")
    ]
    
    # Add any additional tools if provided
    if additional_tools:
        all_tools.extend(additional_tools)
        logger.info(f"Added {len(additional_tools)} additional tools: {[t.name for t in additional_tools]}")

    # Add RAG tools if initially loaded
    if self.rag_tools:
      all_tools.extend(self.rag_tools)
      logger.info(f"✅📚 Added {len(self.rag_tools)} RAG tools to supervisor")

    # Generate CustomSubAgents (pre-created react agents with A2A tools)
    subagents = platform_registry.generate_subagents(agent_prompts, base_model)

    logger.info(f'🔧 Rebuilding with {len(all_tools)} tools and {len(subagents)} subagents')
    logger.info(f'📦 Tools: {[t.name for t in all_tools]}')
    logger.info(f'🤖 Subagents: {[s["name"] for s in subagents]}')

    # Create the Deep Agent with CUSTOM SUBAGENT architecture
    # Each A2A agent is a pre-created react agent (CustomSubAgent) with ONE A2ARemoteAgentConnectTool
    # Benefits:
    # - Main supervisor has NO direct A2A tools (avoids conflicts with write_todos)
    # - Proper task delegation via task() tool (supervisor manages TODOs, delegates to subagents)
    # - Token-by-token streaming from subagents
    # - A2A protocol maintained (each subagent uses its A2ARemoteAgentConnectTool)

    logger.info("🎨 Creating deep agent with system prompt")

    deep_agent = async_create_deep_agent(
      tools=all_tools,  # A2A tools + RAG tools + reflect_on_output for validation
      instructions=system_prompt,  # System prompt enforces TODO-based execution workflow
      subagents=subagents,  # CustomSubAgents for proper task() delegation
      model=base_model,
      # response_format=PlatformEngineerResponse  # Removed: Causes embedded JSON in streaming output
      # Sub-agent DataParts (like Jarvis forms) still work - they're forwarded independently
    )

    # Check if LANGGRAPH_DEV is defined in the environment
    if os.getenv("LANGGRAPH_DEV"):
      checkpointer = None
    else:
      checkpointer = InMemorySaver()

    # Attach checkpointer if desired
    if checkpointer is not None:
      deep_agent.checkpointer = checkpointer

    # Atomically update graph and increment generation
    self._graph = deep_agent
    self._graph_generation += 1

    logger.debug(f"Deep agent created successfully (generation {self._graph_generation})")
    logger.info(f"✅ Deep agent updated with {len(all_agents)} tools and {len(subagents)} subagents")


  async def serve(self, prompt: str, actions: List[Action] = None):
    """
    Processes the input prompt and returns a response from the graph.
    Args:
        prompt (str): The input prompt to be processed by the graph.
        actions (List[Action], optional): List of available actions for dynamic tools.
    Returns:
        str: The response generated by the graph based on the input prompt.
    """
    try:
      logger.debug(f"Received prompt: {prompt}")
      if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Prompt must be a non-empty string.")

      # Auto-inject current date into every query
      # This eliminates need for supervisor to call get_current_date() tool
      from datetime import datetime
      current_date = datetime.now().strftime("%Y-%m-%d")
      current_datetime = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
      date_enhanced_prompt = f"{prompt}\n\n[Current date: {current_date}, Current date/time: {current_datetime}]"
      
      # Convert actions to tools and rebuild graph if needed
      additional_tools = (
          self.convert_actions_to_tools(actions) if actions else None
      )
      if additional_tools:
        with self._graph_lock:
          self._build_graph(additional_tools)
      
      graph = self.get_graph()
      result = await graph.ainvoke({
          "messages": [
              {
                  "role": "user",
                  "content": date_enhanced_prompt
              }
          ],
      }, {"configurable": {"thread_id": uuid.uuid4()}})

      messages = result.get("messages", [])
      if not messages:
        raise RuntimeError("No messages found in the graph response.")

      # Find the last AIMessage with non-empty content
      for message in reversed(messages):
        if isinstance(message, AIMessage) and message.content.strip():
          logger.debug(f"Valid AIMessage found: {message.content.strip()}")
          return message.content.strip()

      raise RuntimeError("No valid AIMessage found in the graph response.")
    except ValueError as ve:
      logger.error(f"ValueError in serve method: {ve}")
      raise ValueError(str(ve))
    except Exception as e:
      logger.error(f"Error in serve method: {e}")
      raise Exception(str(e))

  async def serve_stream(self, prompt: str):
    """
    Processes the input prompt and streams responses from the graph.
    This allows the UI to show the todo list as it's created, before tool calls are made.

    Args:
        prompt (str): The input prompt to be processed by the graph.
    Yields:
        dict: Streaming events from the graph including agent responses and tool calls.
    """
    try:
      logger.warning(f"Received streaming prompt: {prompt}")
      if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Prompt must be a non-empty string.")

      graph = self.get_graph()
      thread_id = str(uuid.uuid4())

      # Stream events from the graph
      async for event in graph.astream_events(
          {
              "messages": [
                  {
                      "role": "user",
                      "content": prompt
                  }
              ],
          },
          {"configurable": {"thread_id": thread_id}},
          version="v2"
      ):

        logger.error(f"Streaming event: {event}")
        # Stream agent response chunks (includes todo list planning)
        if event["event"] == "on_chat_model_stream":
          chunk = event.get("data", {}).get("chunk")
          if chunk and hasattr(chunk, "content") and chunk.content:
            yield {
              "type": "content",
              "data": chunk.content
            }

        # Stream tool call start events
        elif event["event"] == "on_tool_start":
          tool_name = event.get("name", "unknown")
          yield {
            "type": "tool_start",
            "tool": tool_name,
            "data": f"\n\n🔧 Calling {tool_name}...\n"
          }

        # Stream tool results
        elif event["event"] == "on_tool_end":
          tool_name = event.get("name", "unknown")
          yield {
            "type": "tool_end",
            "tool": tool_name,
            "data": f"✅ {tool_name} completed\n"
          }

    except ValueError as ve:
      logger.error(f"ValueError in serve_stream method: {ve}")
      yield {
        "type": "error",
        "data": str(ve)
      }
    except Exception as e:
      logger.error(f"Error in serve_stream method: {e}")
      yield {
        "type": "error",
        "data": str(e)
      }

  async def full_serve(
      self,
      messages: List[Dict[str, Any]],
      actions: List[Action] = None,
      thread_id: str = None,
  ):
    """
    Processes the input messages in HAX format and returns the full conversation history.
    Args:
        messages (List[Dict[str, Any]]): The input messages in HAX format to be processed.
        actions (List[Action], optional): A list of Action objects that can be converted to tools.
        thread_id (str, optional): Thread ID for conversation continuity.
    Returns:
        List[Dict[str, Any]]: The full conversation history in HAX format.
    """
    try:
      from .hax_utils import hax_to_langchain, langchain_to_hax

      langchain_messages = hax_to_langchain(messages)

      logger.debug(f"Received messages: {messages}")
      if not langchain_messages or not isinstance(langchain_messages, list):
        raise ValueError(
          "Messages must be a non-empty list of LangChain messages."
        )

      # Convert actions to tools and rebuild graph if needed
      additional_tools = (
          self.convert_actions_to_tools(actions) if actions else None
      )
      if additional_tools:
        with self._graph_lock:
          self._build_graph(additional_tools)

      # Create initial messages state with proper message sequence
      initial_state = {"messages": langchain_messages}

      # Invoke the graph with proper configuration for message handling
      result = await self.get_graph().ainvoke(
        initial_state,
        {
          "configurable": {
            "thread_id": thread_id or str(uuid.uuid4()),
          },
          "metadata": {
            "hax:emit-messages": True,
            "hax:emit-tool-calls": True,
          },
        },
      )

      # Get and validate messages
      result_messages = result.get("messages", [])
      if not result_messages:
        raise RuntimeError("No messages found in the graph response.")

      logger.info("Converting messages to hax format...")

      hax_messages = langchain_to_hax(result_messages)
      return hax_messages
    except ValueError as ve:
      logger.error(f"ValueError in full_serve method: {ve}")
      raise ValueError(str(ve))
    except Exception as e:
      logger.error(f"Error in full_serve method: {e}")
      raise Exception(str(e))

