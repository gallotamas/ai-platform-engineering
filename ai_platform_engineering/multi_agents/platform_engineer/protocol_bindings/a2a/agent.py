# Copyright 2025 CNOE
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import logging
from collections.abc import AsyncIterable
from typing import Any, Dict, List

# A2A tracing is disabled via cnoe-agent-utils disable_a2a_tracing() in main.py
from a2a.types import Message as A2AMessage
from a2a.types import Task as A2ATask
from a2a.types import TaskArtifactUpdateEvent as A2ATaskArtifactUpdateEvent
from a2a.types import TaskStatusUpdateEvent as A2ATaskStatusUpdateEvent
from ai_platform_engineering.multi_agents.platform_engineer.deep_agent import (
    AIPlatformEngineerMAS,
)
from ai_platform_engineering.multi_agents.platform_engineer.prompts import (
    system_prompt
)
from ai_platform_engineering.multi_agents.platform_engineer.response_format import PlatformEngineerResponse
from cnoe_agent_utils.tracing import TracingManager, trace_agent_stream
from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage, BaseMessage

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class AIPlatformEngineerA2ABinding:
  """
  AI Platform Engineer Multi-Agent System (MAS) for currency conversion.
  """

  SYSTEM_INSTRUCTION = system_prompt

  def __init__(self):
      self.graph = AIPlatformEngineerMAS().get_graph()
      self.tracing = TracingManager()
      self._execution_plan_sent = False

  def _deserialize_a2a_event(self, data: Any):
      """Try to deserialize a dict payload into known A2A models."""
      if not isinstance(data, dict):
          return None
      for model in (A2ATaskStatusUpdateEvent, A2ATaskArtifactUpdateEvent, A2ATask, A2AMessage):
          try:
              return model.model_validate(data)  # type: ignore[attr-defined]
          except Exception:
              continue
      return None

  @trace_agent_stream("platform_engineer", update_input=True)
  async def stream(self, query, context_id, trace_id=None) -> AsyncIterable[dict[str, Any]]:
      logging.debug(f"Starting stream with query: {query}, context_id: {context_id}, trace_id: {trace_id}")
      # Reset execution plan state for each new stream
      self._execution_plan_sent = False
      inputs = {'messages': [('user', query)]}
      config = self.tracing.create_config(context_id)

      # Ensure trace_id is always in config metadata for tools to access
      if 'metadata' not in config:
          config['metadata'] = {}

      if trace_id:
          config['metadata']['trace_id'] = trace_id
          logging.debug(f"Added trace_id to config metadata: {trace_id}")
      else:
          # Try to get trace_id from TracingManager context if not provided
          current_trace_id = self.tracing.get_trace_id()
          if current_trace_id:
              config['metadata']['trace_id'] = current_trace_id
              logging.debug(f"Added trace_id from context to config metadata: {current_trace_id}")
          else:
              logging.debug("No trace_id available from parameter or context")

      logging.debug(f"Created tracing config: {config}")

      try:
          # Track accumulated AI message content for final parsing
          accumulated_ai_content = []
          final_ai_message = None

          # Use astream with multiple stream modes to get both token-level streaming AND custom events
          # stream_mode=['messages', 'custom'] enables:
          # - 'messages': Token-level streaming via AIMessageChunk
          # - 'custom': Custom events from sub-agents via get_stream_writer()
          async for item_type, item in self.graph.astream(inputs, config, stream_mode=['messages', 'custom']):

              # Handle custom A2A event payloads from sub-agents
              if item_type == 'custom' and isinstance(item, dict):
                  # Handle different custom event types
                  if item.get("type") == "a2a_event":
                      # Legacy a2a_event format (text-based)
                      custom_text = item.get("data", "")
                      if custom_text:
                          logging.debug(f"Processing custom a2a_event from sub-agent: {len(custom_text)} chars")
                          yield {
                              "is_task_complete": False,
                              "require_user_input": False,
                              "content": custom_text,
                          }
                      continue
                  elif item.get("type") == "human_prompt":
                      prompt_text = item.get("prompt", "")
                      options = item.get("options", [])
                      logging.debug("Received human-in-the-loop prompt from sub-agent")
                      yield {
                          "is_task_complete": False,
                          "require_user_input": True,
                          "content": prompt_text,
                          "metadata": {"options": options} if options else {},
                      }
                      continue
                  elif item.get("type") == "artifact-update":
                      # New artifact-update format from sub-agents (full A2A event)
                      # Yield the entire event dict for the executor to handle
                      logging.debug("Received artifact-update custom event from sub-agent, forwarding to executor")
                      yield item
                      continue

              # Process message stream
              if item_type != 'messages':
                  continue

              message = item[0] if item else None
              if not message:
                  continue

              # Check if this message has tool_calls (can be in AIMessageChunk or AIMessage)
              has_tool_calls = hasattr(message, "tool_calls") and message.tool_calls
              if has_tool_calls:
                  logging.debug(f"Message with tool_calls detected: type={type(message).__name__}, tool_calls={message.tool_calls}")

              # Stream LLM tokens (includes execution plans and responses)
              if isinstance(message, AIMessageChunk):
                  # Check if this chunk has tool_calls (tool invocation)
                  if hasattr(message, "tool_calls") and message.tool_calls:
                      # This is a tool call chunk - emit tool start notifications
                      for tool_call in message.tool_calls:
                          tool_name = tool_call.get("name", "")
                          # Skip tool calls with empty names (they're partial chunks being streamed)
                          if not tool_name or not tool_name.strip():
                              logging.debug("Skipping tool call with empty name (streaming chunk)")
                              continue

                          logging.debug(f"Tool call started (from AIMessageChunk): {tool_name}")

                          # Stream tool start notification to client with metadata
                          tool_name_formatted = tool_name.title()
                          yield {
                              "is_task_complete": False,
                              "require_user_input": False,
                              "content": f"🔧 Supervisor: Calling Agent {tool_name_formatted}...\n",
                              "tool_call": {
                                  "name": tool_name,
                                  "status": "started",
                                  "type": "notification"
                              }
                          }
                      # Don't process content for tool call chunks
                      continue

                  content = message.content
                  # Normalize content (handle both string and list formats)
                  if isinstance(content, list):
                      text_parts = []
                      for item in content:
                          if isinstance(item, dict):
                              text_parts.append(item.get('text', ''))
                          elif isinstance(item, str):
                              text_parts.append(item)
                          else:
                              text_parts.append(str(item))
                      content = ''.join(text_parts)
                  elif not isinstance(content, str):
                      content = str(content) if content else ''

                  # Accumulate content for post-stream parsing
                  if content:
                      accumulated_ai_content.append(content)

                  if content:  # Only yield if there's actual content
                      # Check for querying announcements and emit as tool_update events
                      import re
                      querying_pattern = r'🔍\s+Querying\s+(\w+)\s+for\s+([^.]+?)\.\.\.'
                      match = re.search(querying_pattern, content)

                      if match:
                          agent_name = match.group(1)
                          purpose = match.group(2)
                          logging.debug(f"Tool update detected: {agent_name} - {purpose}")
                          # Emit as tool_update event
                          yield {
                              "is_task_complete": False,
                              "require_user_input": False,
                              "content": content,
                              "tool_update": {
                                  "name": agent_name.lower(),
                                  "purpose": purpose,
                                  "status": "querying",
                                  "type": "update"
                              }
                          }
                      else:
                          # Regular content - no special handling
                          yield {
                              "is_task_complete": False,
                              "require_user_input": False,
                              "content": content,
                          }

              # Handle AIMessage with tool calls (tool start indicators)
              elif isinstance(message, AIMessage) and hasattr(message, "tool_calls") and message.tool_calls:
                  for tool_call in message.tool_calls:
                      tool_name = tool_call.get("name", "")
                      # Skip tool calls with empty names
                      if not tool_name or not tool_name.strip():
                          logging.debug("Skipping tool call with empty name")
                          continue

                          logging.info(f"Tool call started: {tool_name}")

                      # Stream tool start notification to client with metadata
                      tool_name_formatted = tool_name.title()
                      yield {
                          "is_task_complete": False,
                          "require_user_input": False,
                          "content": f"🔧 Supervisor: Calling Agent {tool_name_formatted}...\n",
                          "tool_call": {
                              "name": tool_name,
                              "status": "started",
                              "type": "notification"
                          }
                      }

              # Handle ToolMessage (tool completion indicators + content)
              elif isinstance(message, ToolMessage):
                  tool_name = message.name if hasattr(message, 'name') else "unknown"
                  tool_content = message.content if hasattr(message, 'content') else ""
                  logging.debug(f"Tool call completed: {tool_name} (content: {len(tool_content)} chars)")

                  # Special handling for write_todos: execution plan vs status updates
                  if tool_name == "write_todos" and tool_content and tool_content.strip():
                      if not self._execution_plan_sent:
                          self._execution_plan_sent = True
                          logging.debug("📋 Emitting initial TODO list as execution_plan_update artifact")
                          # Emit as execution plan artifact for client display in execution plan pane
                          yield {
                              "is_task_complete": False,
                              "require_user_input": False,
                              "artifact": {
                                  "name": "execution_plan_update",
                                  "description": "TODO-based execution plan",
                                  "text": tool_content
                              }
                          }
                      else:
                          logging.debug("📊 Emitting TODO progress update as execution_plan_status_update artifact")
                          # This is a TODO status update (merge=true) - emit as status update
                          # Client should update the execution plan pane in-place, not add to chat
                          yield {
                              "is_task_complete": False,
                              "require_user_input": False,
                              "artifact": {
                                  "name": "execution_plan_status_update",
                                  "description": "TODO progress update",
                                  "text": tool_content
                              }
                          }
                  # Stream other tool content normally (actual results for user)
                  elif tool_content and tool_content.strip():
                      yield {
                          "is_task_complete": False,
                          "require_user_input": False,
                          "content": tool_content + "\n",
                      }

                  # Then stream completion notification
                  tool_name_formatted = tool_name.title()
                  yield {
                      "is_task_complete": False,
                      "require_user_input": False,
                      "content": f"✅ Supervisor: Agent task {tool_name_formatted} completed\n",
                      "tool_result": {
                          "name": tool_name,
                          "status": "completed",
                          "type": "notification"
                      }
                  }

              # Handle final AIMessage (without tool calls) from primary stream
              elif isinstance(message, AIMessage):
                  # This is the final complete AIMessage - store it for post-stream parsing
                  logging.info(f"🎯 CAPTURED final AIMessage from primary stream: type={type(message).__name__}, has_content={hasattr(message, 'content')}")
                  if hasattr(message, 'content'):
                      content_preview = str(message.content)[:200]
                      logging.info(f"🎯 AIMessage content preview: {content_preview}...")
                      accumulated_ai_content.append(str(message.content))
                  final_ai_message = message

      except asyncio.CancelledError:
          logging.warning("⚠️ Primary stream cancelled by client disconnection - parsing final response before exit")
          # Don't return immediately - let post-stream parsing run below
      # Fallback to old method if astream doesn't work
      except Exception as e:
          logging.warning(f"Token-level streaming failed, falling back to message-level: {e}")
          async for item_type, item in self.graph.astream(inputs, config, stream_mode=['messages', 'custom', 'updates']):

              # Handle custom A2A event payloads emitted via get_stream_writer()
              if isinstance(item, dict):
                  if item.get("type") == "a2a_event":
                      event_obj = self._deserialize_a2a_event(item.get("data"))
                      if event_obj is not None:
                          yield event_obj
                          continue
                      else:
                          logging.warning("Supervisor: Received a2a_event but failed to deserialize; ignoring.")
                  elif item.get("type") == "human_prompt":
                      prompt_text = item.get("prompt", "")
                      options = item.get("options", [])
                      yield {
                          "is_task_complete": False,
                          "require_user_input": True,
                          "content": prompt_text,
                          "metadata": {"options": options} if options else {},
                      }
                      continue
              elif item_type == 'messages':
                message = item[0]
              elif 'generate_structured_response' in item:
                yield self.handle_structured_response(item['generate_structured_response']['structured_response'])

              if (
                  isinstance(message, AIMessage)
                  and getattr(message, "tool_calls", None)
                  and len(message.tool_calls) > 0
              ):
                  logging.debug("Detected AIMessage with tool calls, yielding")
                  yield {
                      "is_task_complete": False,
                      "require_user_input": False,
                      "content": "",
                  }
              elif isinstance(message, ToolMessage):
                  # Stream ToolMessage content (includes formatted TODO lists)
                  tool_content = message.content if hasattr(message, 'content') else ""
                  logging.debug(f"Detected ToolMessage with {len(tool_content)} chars, yielding")
                  yield {
                      "is_task_complete": False,
                      "require_user_input": False,
                      "content": tool_content if tool_content else "",
                  }
              elif isinstance(message, AIMessageChunk):
                  # Normalize content to string (AWS Bedrock returns list, OpenAI returns string)
                  content = message.content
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

                  # Accumulate content for final parsing
                  if content:
                      accumulated_ai_content.append(content)

                  yield {
                      "is_task_complete": False,
                      "require_user_input": False,
                      "content": content,
                  }
              elif isinstance(message, AIMessage):
                  # Final complete AIMessage (not a chunk) from fallback stream
                  # Store it for parsing after stream ends
                  logging.info(f"🎯 CAPTURED final AIMessage from fallback stream: type={type(message).__name__}, has_content={hasattr(message, 'content')}")
                  if hasattr(message, 'content'):
                      content_preview = str(message.content)[:200]
                      logging.info(f"🎯 AIMessage content preview: {content_preview}...")
                      accumulated_ai_content.append(str(message.content))
                  final_ai_message = message

      # After EITHER primary or fallback streaming completes, parse the final response to extract is_task_complete
      logging.info(f"🔍 POST-STREAM PARSING: final_ai_message={final_ai_message is not None}, accumulated_chunks={len(accumulated_ai_content)}")

      # Try to use final_ai_message first, otherwise use accumulated content
      if final_ai_message:
          logging.info("✅ Using final AIMessage for structured response parsing")
          # Extract content from AIMessage
          final_content = final_ai_message.content if hasattr(final_ai_message, 'content') else str(final_ai_message)
          logging.info(f"📝 Extracted content from AIMessage: type={type(final_content)}, length={len(str(final_content))}")
          logging.info(f"📝 Content preview: {str(final_content)[:300]}...")
          final_response = self.handle_structured_response(final_content)
          logging.info(f"✅ Parsed response from final AIMessage: is_task_complete={final_response.get('is_task_complete')}")
      elif accumulated_ai_content:
          accumulated_text = ''.join(accumulated_ai_content)
          logging.info(f"⚠️ Using accumulated content ({len(accumulated_text)} chars) for structured response parsing")
          logging.info(f"📝 Accumulated content preview: {accumulated_text[:300]}...")
          final_response = self.handle_structured_response(accumulated_text)
          logging.info(f"✅ Parsed response from accumulated content: is_task_complete={final_response.get('is_task_complete')}")
      else:
          logging.warning("❌ No final message or accumulated content to parse - defaulting to complete")
          final_response = {
              'is_task_complete': True,
              'require_user_input': False,
              'content': '',
          }

      # Yield the final parsed response with correct is_task_complete
      logging.info(f"🚀 YIELDING FINAL RESPONSE: is_task_complete={final_response.get('is_task_complete')}, require_user_input={final_response.get('require_user_input')}, content_length={len(final_response.get('content', ''))}")
      yield final_response

  def handle_structured_response(self, ai_message):
    logging.info(f"🔧 handle_structured_response called: input_type={type(ai_message).__name__}")
    try:
      response_obj = None
      if isinstance(ai_message, PlatformEngineerResponse):
          logging.info("✅ Input is already PlatformEngineerResponse")
          response_obj = ai_message
      elif isinstance(ai_message, dict):
          logging.info("✅ Input is dict, validating as PlatformEngineerResponse")
          response_obj = PlatformEngineerResponse.model_validate(ai_message)
      elif isinstance(ai_message, str):
          raw_content = ai_message.strip()
          logging.info(f"✅ Input is string ({len(raw_content)} chars), attempting to parse JSON")
          # Strip Markdown code fences if present
          if raw_content.startswith('```') and raw_content.endswith('```'):
              if raw_content.startswith('```json'):
                  raw_content = raw_content[7:-3].strip()
                  logging.info("Stripped ```json``` markdown")
              else:
                  raw_content = raw_content[3:-3].strip()
                  logging.info("Stripped ``` markdown")

          # Try to find and parse the last valid PlatformEngineerResponse JSON object
          # The LLM sometimes outputs multiple JSON objects or text before JSON
          # Strategy: Find all potential JSON start positions and try to parse from the LAST valid one

          response_obj = None
          brace_positions = [i for i, c in enumerate(raw_content) if c == '{']

          # Try parsing from each '{' position, starting from the END (last JSON object)
          for start_pos in reversed(brace_positions):
              try:
                  candidate = raw_content[start_pos:]
                  response_obj = PlatformEngineerResponse.model_validate_json(candidate)
                  logging.info(f"✅ Successfully parsed PlatformEngineerResponse from position {start_pos}")
                  break
              except Exception:
                  continue

          if response_obj is None:
              logging.info("❌ Could not parse any valid PlatformEngineerResponse from content")
    except Exception as e:
      logging.warning(f"❌ Failed to deserialize PlatformEngineerResponse: {e}")

    if response_obj is not None:
      logging.info(f"✅ Successfully created response_obj: is_task_complete={response_obj.is_task_complete}, require_user_input={response_obj.require_user_input}")
      result = {
        'is_task_complete': response_obj.is_task_complete,
        'require_user_input': response_obj.require_user_input,
        'content': response_obj.content,
      }
      # Add metadata if present
      if getattr(response_obj, "metadata", None):
          md = response_obj.metadata
          result['metadata'] = {
            'user_input': getattr(md, 'user_input', None),
            'input_fields': [
              {
                'field_name': f.field_name,
                'field_description': f.field_description,
                'field_values': getattr(f, 'field_values', None)
              }
              for f in (md.input_fields or [])
            ] if getattr(md, 'input_fields', None) else None
          }
      logging.info(f"🎉 Returning structured response: is_task_complete={result.get('is_task_complete')}, require_user_input={result.get('require_user_input')}")
      return result

    # Fallback: handle plain text or attempt JSON parsing for backward compatibility
    logging.info("⚠️ Falling back to legacy JSON parsing")
    try:
      content = ai_message if isinstance(ai_message, str) else str(ai_message)

      # Log the raw content for debugging
      logging.info(f"Raw LLM content (fallback handling): {repr(content)}")

      # Strip markdown code block formatting if present
      if content.startswith('```json') and content.endswith('```'):
        content = content[7:-3].strip()  # Remove ```json at start and ``` at end
        logging.info("Stripped ```json``` formatting")
      elif content.startswith('```') and content.endswith('```'):
        content = content[3:-3].strip()  # Remove ``` at start and end
        logging.info("Stripped ``` formatting")

      logging.info(f"Content after stripping: {repr(content)}")

      # If content doesn't look like JSON, treat it as a working text update
      if not (content.startswith('{') or content.startswith('[')):
        logging.info("Content appears to be plain text; returning working structured response.")
        return {
          'is_task_complete': False,
          'require_user_input': False,
          'content': content,
        }

      # Attempt to parse JSON
      response_dict = json.loads(content)
      if isinstance(response_dict, dict):
        logging.info("Successfully parsed JSON response (fallback)")
        return response_dict
      else:
        logging.warning("Parsed JSON is not a dictionary; returning working structured response with text content.")
        return {
          'is_task_complete': False,
          'require_user_input': False,
          'content': content,
        }
    except json.JSONDecodeError as e:
      logging.warning(f"Failed to decode content as JSON, returning working structured response: {e}")
      logging.warning(f"Content that failed to parse: {repr(content)}")
      return {
        'is_task_complete': False,
        'require_user_input': False,
        'content': content,
      }
  
  async def stream_hax(self, messages: List[Dict[str, Any]], actions: List, context_id: str, trace_id: str = None) -> AsyncIterable[dict[str, Any]]:
      """
      Stream with HAX format messages and actions.
      
      This method processes HAX messages (converted from A2A parts) and returns
      A2A formatted events. The conversation history is received as A2A message
      parts and converted to HAX format before being passed to this method.
      
      Input Format (A2A parts converted to HAX messages):
          - text parts with metadata.role → TextMessage (system, user, assistant)
          - data parts with mimeType "application/json+hax" → ActionExecutionMessage
          - data parts with mimeType "application/json+hax-result" → ResultMessage
      
      Args:
          messages: List of HAX messages (full conversation history from A2A parts)
                    Types: TextMessage, ActionExecutionMessage, ResultMessage
          actions: List of ActionInput objects from metadata.hax.clientCapabilities.actions
                   Format: [{ name, description, jsonSchema (string), available? }]
          context_id: Thread/context ID for the conversation
          trace_id: Optional trace ID for observability
      
      Returns:
          AsyncIterable of HAX events:
          - { type: "hax_message", message: {...} } - HAX format messages
          - { is_task_complete: True } - Task completion event
      
      Note: Actions are converted from ActionInput (HAX format) to Action objects
            and used to create dynamic LangChain tools that can be called by the agent.
            Action responses are returned as DataPart with mimeType: "application/json+hax".
      """
      from ai_platform_engineering.multi_agents.platform_engineer.models import Action
      from ai_platform_engineering.multi_agents.platform_engineer.hax_utils import hax_to_langchain, langchain_to_hax
      from ai_platform_engineering.multi_agents.platform_engineer.deep_agent import AIPlatformEngineerMAS
      
      logger.info(f"🌊 STREAM_HAX: Starting with {len(messages)} messages, {len(actions) if actions else 0} actions")
      
      # Manually set up tracing without using the decorator
      # Tracing is handled at the executor level, we just pass trace_id through
      trace_manager = self.tracing
      if trace_id:
          trace_manager.set_trace_id(trace_id)
      
      try:
          # Convert ActionInput[] to Action objects
          # ActionInput format: { name, description, jsonSchema (string), available? }
          action_objects = []
          if actions:
              logger.info(f"📋 STREAM_HAX: Converting {len(actions)} ActionInput objects")
              for action in actions:
                  if isinstance(action, dict):
                      action_name = action.get('name')
                      logger.info(f"   🔧 Action: {action_name}")
                      logger.debug(f"      - description: {action.get('description')[:100] if action.get('description') else 'None'}...")
                      logger.debug(f"      - jsonSchema length: {len(action.get('jsonSchema', ''))} chars")
                      
                      action_objects.append(Action(
                          name=action_name,
                          description=action.get('description'),
                          jsonSchema=action.get('jsonSchema'),
                          available=action.get('available', 'enabled')
                      ))
                  else:
                      action_objects.append(action)
              
              logger.info(f"✅ STREAM_HAX: Converted actions: {[a.name for a in action_objects]}")
          
          # Convert HAX messages to LangChain format
          logger.info(f"🔄 STREAM_HAX: Converting {len(messages)} HAX messages to LangChain format")
          langchain_messages = hax_to_langchain(messages)
          logger.info(f"✅ STREAM_HAX: Got {len(langchain_messages)} LangChain messages")
          
          # Initialize graph with dynamic tools if needed
          if not hasattr(self, 'mas_graph'):
              self.mas_graph = AIPlatformEngineerMAS()
          
          # Convert actions to tools and rebuild graph if needed
          additional_tools = (
              self.mas_graph.convert_actions_to_tools(action_objects) if action_objects else None
          )
          if additional_tools:
              logger.info(f"🔧 STREAM_HAX: Rebuilding graph with {len(additional_tools)} additional tools")
              self.mas_graph.graph = self.mas_graph._build_graph(additional_tools)
          
          # Create configuration with metadata
          config = self.tracing.create_config(context_id)
          if 'metadata' not in config:
              config['metadata'] = {}
          config['metadata']['trace_id'] = trace_id
          config['metadata']['hax:emit-messages'] = True
          config['metadata']['hax:emit-tool-calls'] = True
          
          # Stream responses from the graph
          accumulated_messages = []
          message_count = 0
          
          inputs = {'messages': langchain_messages}
          
          logger.info(f"🌊 STREAM_HAX: Starting graph stream...")
          
          # Use astream with multiple stream modes
          async for item_type, item in self.mas_graph.get_graph().astream(inputs, config, stream_mode=['messages', 'custom']):
              # Handle custom events
              if item_type == 'custom' and isinstance(item, dict):
                  logger.debug(f"📦 STREAM_HAX: Custom event type: {item.get('type')}")
                  # Forward custom events as HAX messages
                  if item.get("type") == "artifact-update":
                      result = item.get('result', {})
                      artifact = result.get('artifact')
                      artifact_metadata = artifact.get('metadata', {}) if artifact else {}
                      if artifact and artifact_metadata.get('mimeType') == 'application/json+hax':
                          logger.info(f"📦 STREAM_HAX: Forwarding HAX artifact-update")
                          yield item
                          continue
              
              # Process message stream
              if item_type != 'messages':
                  continue
              
              message = item[0] if item else None
              if not message:
                  continue
              
              message_count += 1
              msg_type = type(message).__name__
              is_chunk = isinstance(message, AIMessageChunk)
              
              # Log detailed info about each message
              if hasattr(message, 'tool_calls') and message.tool_calls:
                  tool_calls = message.tool_calls
                  logger.info(f"📥 STREAM_HAX: Message[{message_count}] {msg_type} (is_chunk={is_chunk}) with {len(tool_calls)} tool_calls")
                  for tc in tool_calls:
                      tc_name = tc.get('name', 'no-name')
                      tc_args = tc.get('args', {})
                      logger.info(f"   📋 tool_call: {tc_name}, args_keys={list(tc_args.keys()) if tc_args else 'EMPTY'}, args_empty={not bool(tc_args)}")
                      if tc_args:
                          logger.info(f"   📋 args preview: {json.dumps(tc_args)[:300]}...")
                  
                  # SKIP AIMessageChunks with tool_calls - they have incomplete args during streaming
                  # The ToolMessage will contain the complete data (DynamicTool returns the args as JSON)
                  if is_chunk:
                      logger.info(f"   ⏭️ STREAM_HAX: Skipping AIMessageChunk with incomplete tool_calls - waiting for ToolMessage")
                      continue
                      
              elif isinstance(message, ToolMessage):
                  content_preview = str(message.content)[:200] if message.content else "empty"
                  logger.info(f"📥 STREAM_HAX: Message[{message_count}] ToolMessage name={message.name}, content_len={len(message.content) if message.content else 0}")
                  logger.info(f"   📋 content preview: {content_preview}...")
              else:
                  content_preview = str(message.content)[:100] if hasattr(message, 'content') and message.content else "empty"
                  logger.debug(f"📥 STREAM_HAX: Message[{message_count}] {msg_type} (is_chunk={is_chunk}): {content_preview}...")
              
              # Accumulate messages for final conversion
              # Now we skip AIMessageChunks with incomplete tool_calls - ToolMessage has the complete data
              accumulated_messages.append(message)
          
          logger.info(f"📊 STREAM_HAX: Stream complete. Accumulated {len(accumulated_messages)} messages")
          
          # Log accumulated message types for debugging
          chunk_count = sum(1 for m in accumulated_messages if isinstance(m, AIMessageChunk))
          ai_msg_count = sum(1 for m in accumulated_messages if isinstance(m, AIMessage) and not isinstance(m, AIMessageChunk))
          tool_msg_count = sum(1 for m in accumulated_messages if isinstance(m, ToolMessage))
          logger.info(f"   📊 Breakdown: {chunk_count} AIMessageChunks, {ai_msg_count} AIMessages, {tool_msg_count} ToolMessages")
          
          # Convert all accumulated messages to HAX format
          logger.info(f"🔄 STREAM_HAX: Converting {len(accumulated_messages)} messages to HAX format")
          hax_messages = langchain_to_hax(accumulated_messages)
          logger.info(f"✅ STREAM_HAX: Got {len(hax_messages)} HAX messages")
          
          # Log HAX message summary
          action_msgs = [m for m in hax_messages if m.get('type') == 'ActionExecutionMessage']
          result_msgs = [m for m in hax_messages if m.get('type') == 'ResultMessage']
          logger.info(f"   📊 HAX Breakdown: {len(action_msgs)} ActionExecutionMessages, {len(result_msgs)} ResultMessages")
          
          for am in action_msgs:
              args = am.get('arguments', {})
              logger.info(f"   🎬 ActionExecutionMessage: name={am.get('name')}, args_empty={not bool(args) or args == {}}")
          for rm in result_msgs:
              result_len = len(rm.get('result', ''))
              logger.info(f"   🔧 ResultMessage: actionName={rm.get('actionName')}, result_len={result_len}")
          
          # Yield HAX messages as events
          for i, hax_msg in enumerate(hax_messages):
              msg_type = hax_msg.get('type')
              if msg_type == 'ActionExecutionMessage':
                  args = hax_msg.get('arguments', {})
                  logger.info(f"📤 STREAM_HAX: Yielding [{i}] {msg_type}: name={hax_msg.get('name')}, args_empty={not bool(args)}")
              elif msg_type == 'ResultMessage':
                  logger.info(f"📤 STREAM_HAX: Yielding [{i}] {msg_type}: actionName={hax_msg.get('actionName')}")
              else:
                  logger.debug(f"📤 STREAM_HAX: Yielding [{i}] {msg_type}")
              
              yield {
                  "type": "hax_message",
                  "message": hax_msg
              }
          
          # Final completion event
          logger.info("✅ STREAM_HAX: Yielding task completion event")
          yield {
              "is_task_complete": True,
              "require_user_input": False,
              "content": ""
          }
          
      except Exception as e:
          logger.error(f"❌ STREAM_HAX: Error: {e}")
          import traceback
          logger.error(traceback.format_exc())
          yield {
              "is_task_complete": True,
              "require_user_input": False,
              "error": str(e)
          }
      finally:
          # Tracing cleanup is handled by the executor
          pass
