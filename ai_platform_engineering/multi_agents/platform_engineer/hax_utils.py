# Copyright 2025 CNOE
# SPDX-License-Identifier: Apache-2.0

# Source: https://github.com/CopilotKit/CopilotKit/blob/main/sdk-python/copilotkit/langgraph.py
# License: MIT
# Modified: Keeping integration Lightweight and focused on HAX conversation as opposed to full CopilotKit integration

import uuid
import json
import logging
from typing import List, Dict, Any

from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    ToolMessage,
)

logger = logging.getLogger("platform_engineer.hax_utils")


def langchain_to_hax(messages: List[BaseMessage]) -> List[Dict[str, Any]]:
    """
    Convert LangChain messages to HAX format.

    The HAX format splits tool calls into separate messages and maintains
    parent/child relationships between messages.
    """
    logger.info(f"🔄 HAX_UTILS: langchain_to_hax called with {len(messages)} messages")
    logger.info(f"🔄 HAX_UTILS: Message types: {[type(m).__name__ for m in messages]}")
    
    result = []
    tool_call_names = {}  # Track tool names by ID
    tool_call_args = {}   # Track tool args by ID for debugging

    # First pass: collect tool call names and args for reference
    for i, message in enumerate(messages):
        msg_type = type(message).__name__
        is_chunk = isinstance(message, AIMessageChunk)
        
        if isinstance(message, AIMessage):
            tool_calls = message.tool_calls or []
            if tool_calls:
                logger.info(f"🔍 HAX_UTILS: Message[{i}] ({msg_type}, is_chunk={is_chunk}) has {len(tool_calls)} tool_calls")
                for tc in tool_calls:
                    tc_id = tc.get("id", "no-id")
                    tc_name = tc.get("name", "no-name")
                    tc_args = tc.get("args", {})
                    tool_call_names[tc_id] = tc_name
                    tool_call_args[tc_id] = tc_args
                    logger.info(f"   📋 HAX_UTILS: tool_call[{tc_id}]: name={tc_name}, args_keys={list(tc_args.keys()) if tc_args else 'EMPTY'}, args_len={len(json.dumps(tc_args)) if tc_args else 0}")
            else:
                content_preview = str(message.content)[:100] if message.content else "empty"
                logger.debug(f"🔍 HAX_UTILS: Message[{i}] ({msg_type}) no tool_calls, content: {content_preview}...")

    logger.info(f"📊 HAX_UTILS: First pass collected {len(tool_call_names)} tool_calls: {list(tool_call_names.values())}")

    # Second pass: convert messages
    for i, message in enumerate(messages):
        content = message.content
        message_id = getattr(message, "id", str(uuid.uuid4()))
        msg_type = type(message).__name__
        is_chunk = isinstance(message, AIMessageChunk)

        if isinstance(message, HumanMessage):
            result.append(
                {
                    "type": "TextMessage",
                    "role": "user",
                    "content": content,
                    "id": message_id,
                }
            )
        elif isinstance(message, SystemMessage):
            result.append(
                {
                    "type": "TextMessage",
                    "role": "system",
                    "content": content,
                    "id": message_id,
                }
            )
        elif isinstance(message, AIMessage):
            # Add AI response message
            if content:
                content_preview = str(content)[:200]
                logger.info(f"📝 HAX_UTILS: Message[{i}] ({msg_type}, is_chunk={is_chunk}) creating TextMessage: {content_preview}...")
                result.append(
                    {
                        "type": "TextMessage",
                        "role": "assistant",
                        "content": content,
                        "id": message_id,
                    }
                )

            # Add separate messages for each tool call
            tool_calls = message.tool_calls or []
            for tool_call in tool_calls:
                action_id = tool_call.get("id", str(uuid.uuid4()))
                tool_name = tool_call["name"]
                tool_args = tool_call["args"]
                
                logger.info(f"🎬 HAX_UTILS: Message[{i}] ({msg_type}, is_chunk={is_chunk}) creating ActionExecutionMessage:")
                logger.info(f"   📋 name: {tool_name}")
                logger.info(f"   📋 action_id: {action_id}")
                logger.info(f"   📋 arguments: {json.dumps(tool_args)[:500] if tool_args else 'EMPTY ({})'}") 
                logger.info(f"   ⚠️  ARGS EMPTY: {not bool(tool_args) or tool_args == {}}")
                
                result.append(
                    {
                        "type": "ActionExecutionMessage",
                        "id": action_id,
                        "parentMessageId": message_id,
                        "name": tool_name,
                        "arguments": tool_args,
                    }
                )
        elif isinstance(message, ToolMessage):
            tool_call_id = message.tool_call_id
            action_name = tool_call_names.get(tool_call_id, message.name or "")
            
            content_preview = str(content)[:300] if content else "empty"
            logger.info(f"🔧 HAX_UTILS: Message[{i}] ToolMessage processing:")
            logger.info(f"   📋 tool_call_id: {tool_call_id}")
            logger.info(f"   📋 actionName: {action_name}")
            logger.info(f"   📋 content (preview): {content_preview}...")
            logger.info(f"   📋 content length: {len(content) if content else 0} chars")
            
            # For HAX actions: ToolMessage content IS the action parameters
            # (DynamicTool returns json.dumps(kwargs) - the actual arguments)
            # Create both ActionExecutionMessage AND ResultMessage for HAX actions
            if content:
                try:
                    parsed_args = json.loads(content)
                    if isinstance(parsed_args, dict):
                        logger.info(f"   ✅ HAX_UTILS: Creating ActionExecutionMessage from ToolMessage (HAX action)")
                        logger.info(f"   📋 Parsed args keys: {list(parsed_args.keys())}")
                        result.append({
                            "type": "ActionExecutionMessage",
                            "id": tool_call_id,
                            "parentMessageId": message_id,
                            "name": action_name,
                            "arguments": parsed_args,  # The actual parameters from DynamicTool!
                        })
                        # Also emit ResultMessage to indicate the action was executed
                        result_message_id = str(uuid.uuid4())
                        logger.info(f"   📦 HAX_UTILS: Creating ResultMessage for HAX action (id={result_message_id})")
                        result.append({
                            "type": "ResultMessage",
                            "id": result_message_id,
                            "actionName": action_name,
                            "actionExecutionId": tool_call_id,
                            "result": json.dumps({"status": "executed", "action": action_name}),
                        })
                        continue  # Skip the fallback ResultMessage below
                except json.JSONDecodeError:
                    logger.debug(f"   ℹ️ HAX_UTILS: Content is not JSON, creating ResultMessage only")
            
            # Fallback: create ResultMessage for non-HAX tools (content is not valid JSON dict)
            logger.info(f"   📦 HAX_UTILS: Creating ResultMessage (non-HAX tool)")
            tool_result = {
                "type": "ResultMessage",
                "id": message_id,
                "actionName": action_name,
                "actionExecutionId": tool_call_id,
                "result": content,
            }
            result.append(tool_result)

    logger.info(f"✅ HAX_UTILS: langchain_to_hax produced {len(result)} HAX messages")
    for i, msg in enumerate(result):
        msg_type = msg.get("type")
        if msg_type == "ActionExecutionMessage":
            args = msg.get("arguments", {})
            logger.info(f"   [{i}] {msg_type}: name={msg.get('name')}, args_empty={not bool(args) or args == {}}")
        elif msg_type == "ResultMessage":
            logger.info(f"   [{i}] {msg_type}: actionName={msg.get('actionName')}, result_len={len(msg.get('result', ''))}")
        else:
            logger.debug(f"   [{i}] {msg_type}: role={msg.get('role')}")
    
    return result


def hax_to_langchain(
    messages: List[Dict[str, Any]], use_function_call: bool = False
) -> List[BaseMessage]:
    """
    Convert HAX messages to LangChain format.

    Args:
        messages: List of HAX messages
        use_function_call: If True, uses function_call format instead of tool_calls
    """
    logger.info(f"🔄 HAX_UTILS: hax_to_langchain called with {len(messages)} HAX messages")
    
    result = []
    processed_action_executions = set()

    for i, message in enumerate(messages):
        msg_type = message.get("type")
        
        if msg_type == "TextMessage":
            role = message.get("role")
            content_preview = str(message.get("content", ""))[:100]
            logger.debug(f"📝 HAX_UTILS: [{i}] TextMessage role={role}: {content_preview}...")
            
            if message["role"] == "user":
                result.append(
                    HumanMessage(content=message["content"], id=message["id"])
                )
            elif message["role"] == "system":
                result.append(
                    SystemMessage(content=message["content"], id=message["id"])
                )
            elif message["role"] == "assistant":
                result.append(AIMessage(content=message["content"], id=message["id"]))

        elif msg_type == "ActionExecutionMessage":
            action_name = message.get("name")
            action_args = message.get("arguments", {})
            logger.info(f"🎬 HAX_UTILS: [{i}] ActionExecutionMessage: name={action_name}, args={json.dumps(action_args)[:200] if action_args else 'EMPTY'}")
            
            if use_function_call:
                result.append(
                    AIMessage(
                        id=message["id"],
                        content="",
                        additional_kwargs={
                            "function_call": {
                                "name": message["name"],
                                "arguments": json.dumps(message["arguments"]),
                            }
                        },
                    )
                )
            else:
                # Group tool calls by parent message
                message_id = message.get("parentMessageId", message["id"])
                if message_id in processed_action_executions:
                    logger.debug(f"   ⏭️  Already processed parent {message_id}, skipping")
                    continue

                processed_action_executions.add(message_id)
                tool_calls = []

                # Find all tool calls for this parent message
                for msg in messages:
                    if msg.get("type") == "ActionExecutionMessage" and (
                        msg.get("parentMessageId") == message_id
                        or msg["id"] == message_id
                    ):
                        tool_calls.append(
                            {
                                "id": msg["id"],
                                "name": msg["name"],
                                "args": msg["arguments"],
                            }
                        )

                logger.info(f"   📋 HAX_UTILS: Grouped {len(tool_calls)} tool_calls for parent {message_id}")
                result.append(
                    AIMessage(id=message_id, content="", tool_calls=tool_calls)
                )

        elif msg_type == "ResultMessage":
            result_preview = str(message.get("result", ""))[:200]
            logger.info(f"🔧 HAX_UTILS: [{i}] ResultMessage: actionName={message.get('actionName')}, result={result_preview}...")
            result.append(
                ToolMessage(
                    id=message["id"],
                    content=message["result"],
                    name=message["actionName"],
                    tool_call_id=message["actionExecutionId"],
                )
            )

    logger.info(f"✅ HAX_UTILS: hax_to_langchain produced {len(result)} LangChain messages: {[type(m).__name__ for m in result]}")
    return result


# MIME types for A2A parts
HAX_ACTION_MIME_TYPE = "application/json+hax"
HAX_RESULT_MIME_TYPE = "application/json+hax-result"


def a2a_parts_to_hax_messages(parts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Convert A2A message parts to HAX message format.
    
    A2A parts come in three types:
    - text parts with metadata.role → TextMessage
    - data parts with mimeType "application/json+hax" → ActionExecutionMessage
    - data parts with mimeType "application/json+hax-result" → ResultMessage
    
    Args:
        parts: List of A2A message parts
        
    Returns:
        List of HAX messages in the format expected by hax_to_langchain()
    """
    logger.info(f"🔄 HAX_UTILS: a2a_parts_to_hax_messages called with {len(parts)} parts")
    
    result = []
    
    for i, part in enumerate(parts):
        kind = part.get("kind")
        
        if kind == "text":
            # Text part → TextMessage
            text = part.get("text", "")
            metadata = part.get("metadata", {})
            role = metadata.get("role", "user")
            msg_id = metadata.get("id", str(uuid.uuid4()))
            
            logger.debug(f"📝 HAX_UTILS: [{i}] text part -> TextMessage (role={role})")
            result.append({
                "type": "TextMessage",
                "role": role,
                "content": text,
                "id": msg_id,
            })
            
        elif kind == "data":
            # Data part - check mimeType
            metadata = part.get("metadata", {})
            mime_type = metadata.get("mimeType", "")
            data = part.get("data", {})
            
            if mime_type == HAX_ACTION_MIME_TYPE:
                # ActionExecutionMessage
                msg_type = data.get("type", "ActionExecutionMessage")
                action_id = data.get("id", str(uuid.uuid4()))
                action_name = data.get("name", "")
                action_args = data.get("arguments", {})
                parent_id = data.get("parentMessageId")
                
                logger.info(f"🎬 HAX_UTILS: [{i}] data part (hax) -> ActionExecutionMessage (name={action_name})")
                result.append({
                    "type": "ActionExecutionMessage",
                    "id": action_id,
                    "name": action_name,
                    "arguments": action_args,
                    "parentMessageId": parent_id,
                })
                
            elif mime_type == HAX_RESULT_MIME_TYPE:
                # ResultMessage
                result_id = data.get("id", str(uuid.uuid4()))
                action_exec_id = data.get("actionExecutionId", "")
                action_name = data.get("actionName", "")
                result_content = data.get("result", "")
                
                logger.info(f"🔧 HAX_UTILS: [{i}] data part (hax-result) -> ResultMessage (actionName={action_name})")
                result.append({
                    "type": "ResultMessage",
                    "id": result_id,
                    "actionExecutionId": action_exec_id,
                    "actionName": action_name,
                    "result": result_content,
                })
            else:
                logger.debug(f"⚠️ HAX_UTILS: [{i}] data part with unknown mimeType: {mime_type}, skipping")
        else:
            logger.debug(f"⚠️ HAX_UTILS: [{i}] unknown part kind: {kind}, skipping")
    
    logger.info(f"✅ HAX_UTILS: a2a_parts_to_hax_messages produced {len(result)} HAX messages")
    
    # Log summary
    text_msgs = [m for m in result if m.get("type") == "TextMessage"]
    action_msgs = [m for m in result if m.get("type") == "ActionExecutionMessage"]
    result_msgs = [m for m in result if m.get("type") == "ResultMessage"]
    logger.info(f"   📊 Breakdown: {len(text_msgs)} TextMessages, {len(action_msgs)} ActionExecutionMessages, {len(result_msgs)} ResultMessages")
    
    return result
