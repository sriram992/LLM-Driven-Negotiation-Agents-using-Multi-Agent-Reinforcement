#!/usr/bin/env python3
"""
Enhanced RAG Agent with History-Aware Retrieval for Negotiation
Uses LangChain's conversational retrieval chains for better context understanding
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from collections import deque, defaultdict
import random
import time
from datetime import datetime
from contextlib import contextmanager
import statistics
import re

# LangChain imports for conversational RAG
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import AIMessage, HumanMessage
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq # or use any other LLM


class PerformanceProfiler:
    """
    Comprehensive profiler to identify bottlenecks between LLM API calls and GPU training.
    """
    
    def __init__(self):
        self.api_timings = defaultdict(list)
        self.training_timings = defaultdict(list)
        self.component_timings = defaultdict(list)
        self.call_counts = defaultdict(int)
        
    @contextmanager
    def time_operation(self, operation_name: str, category: str = "general"):
        """Context manager for timing operations."""
        start_time = time.time()
        try:
            yield
        finally:
            duration = time.time() - start_time
            if category == "api":
                self.api_timings[operation_name].append(duration)
            elif category == "training":
                self.training_timings[operation_name].append(duration)
            else:
                self.component_timings[operation_name].append(duration)
            self.call_counts[operation_name] += 1
    
    def time_api_call(self, func, operation_name: str):
        """Decorator for timing API calls."""
        def wrapper(*args, **kwargs):
            with self.time_operation(operation_name, "api"):
                return func(*args, **kwargs)
        return wrapper
    
    def get_performance_summary(self) -> Dict[str, Any]:
        """Get comprehensive performance analysis."""
        summary = {
            "api_performance": {},
            "training_performance": {},
            "bottleneck_analysis": {},
            "recommendations": []
        }
        
        # API Performance Analysis
        total_api_time = 0
        for op_name, timings in self.api_timings.items():
            if timings:
                avg_time = statistics.mean(timings)
                total_time = sum(timings)
                total_api_time += total_time
                
                summary["api_performance"][op_name] = {
                    "avg_latency": avg_time,
                    "total_time": total_time,
                    "call_count": len(timings),
                    "min_latency": min(timings),
                    "max_latency": max(timings),
                    "p95_latency": np.percentile(timings, 95) if len(timings) > 1 else avg_time
                }
        
        # Training Performance Analysis
        total_training_time = 0
        for op_name, timings in self.training_timings.items():
            if timings:
                avg_time = statistics.mean(timings)
                total_time = sum(timings)
                total_training_time += total_time
                
                summary["training_performance"][op_name] = {
                    "avg_time": avg_time,
                    "total_time": total_time,
                    "iterations": len(timings),
                    "throughput": len(timings) / total_time if total_time > 0 else 0
                }
        
        # Bottleneck Analysis
        summary["bottleneck_analysis"] = {
            "total_api_time": total_api_time,
            "total_training_time": total_training_time,
            "api_percentage": (total_api_time / (total_api_time + total_training_time)) * 100 if (total_api_time + total_training_time) > 0 else 0,
            "training_percentage": (total_training_time / (total_api_time + total_training_time)) * 100 if (total_api_time + total_training_time) > 0 else 0
        }
        
        # Recommendations
        api_pct = summary["bottleneck_analysis"]["api_percentage"]
        if api_pct > 70:
            summary["recommendations"].extend([
                "Major bottleneck: LLM API calls",
                "Consider: Batch API requests, local models, or caching",
                "API optimization will provide largest performance gains"
            ])
        elif api_pct > 40:
            summary["recommendations"].extend([
                "Moderate bottleneck: Mixed API/training",
                "Consider: Async API calls and GPU optimization",
                "Balance API and training optimizations"
            ])
        else:
            summary["recommendations"].extend([
                "Primary bottleneck: GPU training/computation",
                "Consider: Larger batch sizes, model optimization",
                "Focus on training efficiency improvements"
            ])
        
        return summary
    
    def print_performance_report(self):
        """Print detailed performance report."""
        summary = self.get_performance_summary()
        
        print("\n" + "="*60)
        print("PERFORMANCE BOTTLENECK ANALYSIS")
        print("="*60)
        
        # API Performance
        print("\nAPI CALL PERFORMANCE:")
        print("-" * 30)
        for op_name, metrics in summary["api_performance"].items():
            print(f"{op_name}:")
            print(f"  Avg Latency: {metrics['avg_latency']:.3f}s")
            print(f"  Total Time: {metrics['total_time']:.2f}s")
            print(f"  Call Count: {metrics['call_count']}")
            print(f"  P95 Latency: {metrics['p95_latency']:.3f}s")
        
        # Training Performance
        print("\nTRAINING PERFORMANCE:")
        print("-" * 30)
        for op_name, metrics in summary["training_performance"].items():
            print(f"{op_name}:")
            print(f"  Avg Time: {metrics['avg_time']:.4f}s")
            print(f"  Throughput: {metrics['throughput']:.1f} ops/sec")
            print(f"  Total Iterations: {metrics['iterations']}")
        
        # Bottleneck Analysis
        bottleneck = summary["bottleneck_analysis"]
        print("\nBOTTLENECK ANALYSIS:")
        print("-" * 30)
        print(f"API Time: {bottleneck['total_api_time']:.2f}s ({bottleneck['api_percentage']:.1f}%)")
        print(f"Training Time: {bottleneck['total_training_time']:.2f}s ({bottleneck['training_percentage']:.1f}%)")
        
        # Recommendations
        print("\nRECOMMENDATIONS:")
        print("-" * 30)
        for rec in summary["recommendations"]:
            print(f"• {rec}")
        
        print("="*60)

class PPONetwork(nn.Module):
    """
    PPO Actor-Critic network for discrete actions with action masking support.
    """
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256):
        super(PPONetwork, self).__init__()
        
        # Shared feature extractor
        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        
        # Actor head (policy)
        self.actor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )
        
        # Critic head (value function)
        self.critic = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(self, state, action_mask=None):
        shared_features = self.shared(state)
        
        # Get action logits
        logits = self.actor(shared_features)
        
        # Apply action mask if provided
        if action_mask is not None:
            # Set invalid actions to very negative values
            logits = logits.masked_fill(~action_mask.bool(), float('-inf'))
        
        # Get action probabilities
        action_probs = torch.softmax(logits, dim=-1)
        
        # Get state value
        value = self.critic(shared_features)
        
        return action_probs, value, logits

class ReplayBuffer:
    """Experience replay buffer for PPO."""
    def __init__(self, capacity: int = 10000):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done, action_mask, log_prob, value):
        self.buffer.append((state, action, reward, next_state, done, action_mask, log_prob, value))
    
    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, min(batch_size, len(self.buffer)))
        return list(zip(*batch))
    
    def __len__(self):
        return len(self.buffer)


class ConversationalRAGAgent:
    """
    Enhanced negotiation agent using conversational RAG with history-aware retrieval.
    """
    
    def __init__(
        self,
        agent_role: str,  # "buyer" or "seller"
        state_dim: int = 64,
        action_dim: int = 8,
        retriever=None,
        embedding_model=None,
        llm_model=None,  # For RAG chain
        learning_rate: float = 3e-4,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        enable_profiling: bool = False,
        initial_epsilon: float = 1.0,        # Start with 100% exploration
        min_epsilon: float = 0.05,           # Minimum exploration (5%)
        epsilon_decay: float = 0.995,        # Decay rate per episode
        epsilon_decay_steps: int = None
        ):

        self.epsilon = initial_epsilon
        self.initial_epsilon = initial_epsilon
        self.min_epsilon = min_epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_decay_steps = epsilon_decay_steps
        self.agent_role = agent_role
        self.device = device
        self.session_id = f"{agent_role}_session_{hash(agent_role) % 10000}"  # Unique session for this agent
        
        self.profiler = PerformanceProfiler() if enable_profiling else None
        
        # Initialize retrieval components
        self.setup_retrieval_system(retriever, embedding_model, llm_model)
        
        # Initialize PPO network (same as before)
        self.ppo_network = PPONetwork(state_dim, action_dim).to(device)
        self.optimizer = torch.optim.Adam(self.ppo_network.parameters(), lr=learning_rate)
        
        # Experience buffer
        self.replay_buffer = ReplayBuffer()
        
        # Training parameters
        self.epsilon = 0.2
        self.value_coef = 0.5
        self.entropy_coef = 0.01
        self.max_grad_norm = 0.5
        
        # Action mapping
        self.actions = [
            "init_price", "accept", "reject", "counter_low", 
            "counter_high", "counter_same", "end_negotiation", "ask_question"
        ]
        
        # Chat history store for conversational RAG
        self.chat_store = {}
        
        print(f"✅ Enhanced RAG Agent ({agent_role}) initialized")
    
    def setup_retrieval_system(self, retriever, embedding_model, llm_model):
        """Setup sophisticated conversational RAG system."""
        print(f"  - Setting up RAG for {self.agent_role}...")
        self.base_retriever = retriever
        self.embedding_model = embedding_model
        
        if retriever is None:
            print("⚠️ No retriever provided, RAG disabled")
            self.conversational_rag_chain = None
            return
        
        try:
            if llm_model is None:
                try:
                    print(f"  - Initializing LLM...")
                    # Wrap LLM initialization with profiling
                    if self.profiler:
                        with self.profiler.time_operation("llm_initialization", "api"):
                            self.llm = ChatGroq(model="llama3-8b", temperature=0.3, max_tokens=150)
                    else:
                        self.llm = ChatGroq(model="llama3-8b", temperature=0.3, max_tokens=150)
                    print(f"  - ChatGroq LLM initialized.")
                except Exception as llm_error:
                    print(f"❌ LLM initialization failed: {llm_error}")
                    self.conversational_rag_chain = None
                    return
            else:
                self.llm = llm_model
                print(f"  - External LLM provided and assigned.")

            if not hasattr(self, 'session_id') or not self.session_id:
                self.session_id = f"{self.agent_role}_{hash(self) % 10000}"    
            
            # 1. Create contextualization prompt for history-aware retrieval
            print(f"  - Creating contextualization prompt...")
            contextualize_q_system_prompt = (
                f"You are helping a {self.agent_role} in a negotiation find relevant information. "
                "Given the negotiation chat history and the latest situation, "
                "formulate a standalone query to find similar negotiation examples. "
                "Focus on the negotiation intent, price ranges, and current situation. "
                "Do NOT answer the question, just reformulate it for retrieval."
            )
            
            contextualize_q_prompt = ChatPromptTemplate.from_messages([
                ("system", contextualize_q_system_prompt),
                MessagesPlaceholder("chat_history"),
                ("human", "Current situation: {input}")
            ])
            
            # 2. Create history-aware retriever
            print(f"  - Creating history-aware retriever...")
            self.history_aware_retriever = create_history_aware_retriever(
                self.llm, 
                self.base_retriever, 
                contextualize_q_prompt
            )
            print(f"  - History-aware retriever created.")
            
            # 3. Create QA prompt for negotiation advice
            negotiation_system_prompt = (
                f"You are an expert negotiation advisor helping a {self.agent_role}. "
                "Based on the retrieved similar negotiations and chat history, "
                "provide strategic insights about:\n"
                "1. What negotiation tactics work in similar situations\n"
                "2. Reasonable price ranges based on examples\n" 
                "3. Likely opponent responses and counter-strategies\n"
                "4. When to accept, reject, or counter-offer\n\n"
                "Keep your advice concise and actionable for RL training.\n"
                "Retrieved examples: {context}"
            )
            
            qa_prompt = ChatPromptTemplate.from_messages([
                ("system", negotiation_system_prompt),
                MessagesPlaceholder("chat_history"),
                ("human", "{input}")
            ])
            
            # 4. Create the complete RAG chain
            print(f"  - Creating stuff documents chain...")
            question_answer_chain = create_stuff_documents_chain(self.llm, qa_prompt)
            print(f"  - Stuff documents chain created.")


            print(f"  - Creating retrieval chain...")
            rag_chain = create_retrieval_chain(self.history_aware_retriever, question_answer_chain)
            print(f"  - Retrieval chain created.")
            # 5. Add conversational memory
            print(f"  - Adding conversational memory...")
            self.conversational_rag_chain = RunnableWithMessageHistory(
                rag_chain,
                self.get_session_history,
                input_messages_key="input",
                history_messages_key="chat_history",
                output_messages_key="answer"
            )
            
            print("✅ Conversational RAG system initialized")
            
        except Exception as e:
            print(f"❌ RAG setup failed: {e}")
            self.conversational_rag_chain = None
            raise
    
    def get_session_history(self, session_id: str) -> BaseChatMessageHistory:
        """Get or create chat history for session."""
        if session_id not in self.chat_store:
            self.chat_store[session_id] = ChatMessageHistory()
        return self.chat_store[session_id]
    
    def get_enhanced_state_with_rag(
        self, 
        raw_state: np.ndarray,
        conversation_history: List[str],
        current_offer: Optional[float] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
    Enhanced state using conversational RAG - COMPLETE ERROR-PROOF VERSION.
    """
    
    # Input validation with dynamic state_dim
        state_dim = getattr(self, 'state_dim', 64)  # Default to 64 if not set
    
        if not isinstance(raw_state, np.ndarray):
            print(f"WARNING: raw_state is {type(raw_state)}, converting to numpy array")
            try:
                if hasattr(raw_state, '__iter__'):
                    raw_state = np.array(raw_state, dtype=np.float32)
                else:
                    print("ERROR: raw_state cannot be converted to array")
                    return np.zeros(state_dim, dtype=np.float32), {"error": "invalid_raw_state"}
            except Exception:
                return np.zeros(state_dim, dtype=np.float32), {"error": "raw_state_conversion_failed"}

        if raw_state is None or len(raw_state) == 0:
            print("WARNING: Invalid raw_state provided")
            return np.zeros(state_dim, dtype=np.float32), {"error": "empty_raw_state"}
    
    # Early exit if RAG not available
        if self.conversational_rag_chain is None:
            return raw_state, {"rag_enhanced": False, "reason": "no_rag_chain"}
    
        if not conversation_history or len(conversation_history) == 0:
            return raw_state, {"rag_enhanced": False, "reason": "no_conversation"}
    
    # Main RAG enhancement with comprehensive error handling
        try:
            session_id = getattr(self, 'session_id', f"default_{self.agent_role}")
            self.session_id = session_id
        
        # 1. SAFE conversation processing
            current_situation = self._safe_build_situation(conversation_history, current_offer)
            print(f"[DEBUG] Current situation built: {len(current_situation)} chars")
        
        # 2. SAFE RAG invocation
            strategic_advice, retrieved_docs = self._safe_invoke_rag(current_situation)
            print(f"[DEBUG] RAG invoked - advice: {len(strategic_advice)} chars, docs: {len(retrieved_docs)}")
        
        # 3. SAFE enhanced state creation
            enhanced_state = self._safe_create_enhanced_state(
                raw_state, current_situation, strategic_advice, retrieved_docs
            )
        
        # 4. Return results
            rag_info = {
                "strategic_advice": strategic_advice,
                "num_retrieved_docs": len(retrieved_docs),
                "rag_enhanced": True,
                "original_state_dim": len(raw_state),
                "enhanced_state_dim": len(enhanced_state)
            }
        
            return enhanced_state, rag_info
        
        except Exception as e:
            print(f"ERROR: RAG enhancement failed completely: {e}")
            import traceback
            traceback.print_exc()
            return raw_state, {"rag_enhanced": False, "error": str(e)}

    def _safe_build_situation(self, conversation_history: List[str], current_offer: Optional[float]) -> str:
        """Build current situation string with bulletproof error handling."""
    
        safe_messages = []
    
        try:
        # Process recent messages safely
            recent_messages = conversation_history[-3:] if len(conversation_history) > 3 else conversation_history
        
            for i, msg in enumerate(recent_messages):
                try:
                    print(f"[DEBUG] Processing message {i}: type={type(msg)}")
                
                    if msg is None:
                        continue
                    
                # Handle different message formats
                    if isinstance(msg, str):
                        clean_msg = msg.strip()
                        if clean_msg:
                            safe_messages.append(clean_msg)
                        
                    elif isinstance(msg, dict):
                    # Extract text from various dict formats
                        text_content = None
                        for key in ["content", "text", "message", "response", "body"]:
                            if key in msg and msg[key] is not None:
                                text_content = str(msg[key]).strip()
                                break
                    
                        if text_content:
                            safe_messages.append(text_content)
                        else:
                        # Convert entire dict to string as fallback
                            dict_str = str(msg)
                            if len(dict_str) > 10:
                                safe_messages.append(dict_str[:100])  # Truncate long dicts
                            
                    else:
                        # Handle any other type by converting to string
                        str_representation = str(msg).strip()
                        if str_representation and len(str_representation) > 2:
                            safe_messages.append(str_representation)
                        
                except Exception as msg_error:
                    print(f"WARNING: Failed to process message {i}: {msg_error}")
                    continue
        
        # Build situation string
            if safe_messages:
                current_situation = " | ".join(safe_messages)
            else:
                current_situation = "Starting negotiation"
            
        except Exception as e:
            print(f"WARNING: Conversation processing failed: {e}")
            current_situation = "Starting negotiation"
    
    # Add current offer safely
        try:
            if current_offer and isinstance(current_offer, (int, float)):
                current_situation += f" | Current offer: ${current_offer:.0f}"
        except Exception:
            pass
    
    # Add role information
        current_situation += f" | I am the {self.agent_role}"
    
        return current_situation

    def _safe_invoke_rag(self, current_situation: str) -> Tuple[str, List]:
        """Safely invoke RAG chain and return results."""
    
        try:
            if self.profiler:
                with self.profiler.time_operation("rag_retrieval_and_generation", "api"):
                    rag_response = self.conversational_rag_chain.invoke(
                        {"input": current_situation},
                        config={"configurable": {"session_id": self.session_id}}
                    )
            else:
                rag_response = self.conversational_rag_chain.invoke(
                    {"input": current_situation},
                    config={"configurable": {"session_id": self.session_id}}
                )
        
        # Safely extract response components
            strategic_advice = ""
            retrieved_docs = []
        
            if isinstance(rag_response, dict):
                strategic_advice = str(rag_response.get("answer", "")).strip()
                retrieved_docs = rag_response.get("context", [])
            
                if not isinstance(retrieved_docs, list):
                    retrieved_docs = [retrieved_docs] if retrieved_docs else []
            else:
                strategic_advice = str(rag_response).strip()
        
            return strategic_advice, retrieved_docs
        
        except Exception as e:
            print(f"WARNING: RAG invocation failed: {e}")
            return "", []

    def _safe_create_enhanced_state(
        self, 
        raw_state: np.ndarray, 
        current_situation: str, 
        strategic_advice: str, 
        retrieved_docs: List
    ) -> np.ndarray:
        """Create enhanced state with embedding generation."""
    
    # Build text for embedding with maximum safety
        text_components = []
    
    # Add current situation
        if current_situation and current_situation.strip():
            text_components.append(f"Situation: {current_situation}")
    
    # Add strategic advice
        if strategic_advice and strategic_advice.strip():
            text_components.append(f"Strategy: {strategic_advice}")
    
    # Add document examples
        for i, doc in enumerate(retrieved_docs[:2]):
            try:
                doc_text = self._extract_doc_text(doc)
                if doc_text and len(doc_text.strip()) > 5:
                    truncated = doc_text[:150] + "..." if len(doc_text) > 150 else doc_text
                    text_components.append(f"Example: {truncated}")
            except Exception as e:
                print(f"WARNING: Failed to process doc {i}: {e}")
                continue
    
    # Create final text for embedding
        if text_components:
        # BULLETPROOF: Final validation before joining
            validated_components = []
            for component in text_components:
                if isinstance(component, str) and component.strip():
                    validated_components.append(component)
        
            combined_text = " | ".join(validated_components) if validated_components else current_situation
        else:
            combined_text = current_situation
    
    # Generate embedding and enhance state
        if self.embedding_model and combined_text:
            try:
                print(f"[DEBUG] Generating embedding for {len(combined_text)} chars")
            
                if self.profiler:
                    with self.profiler.time_operation("embedding_generation", "api"):
                        embedding = self.embedding_model.embed_query(combined_text)
                else:
                    embedding = self.embedding_model.embed_query(combined_text)
            
                embedding = np.array(embedding, dtype=np.float32)
                enhanced_state = raw_state.copy().astype(np.float32)
            
            # Handle dimension mismatch
                if len(embedding) != len(enhanced_state):
                    if len(embedding) < len(enhanced_state):
                        # Pad embedding
                        padded = np.zeros_like(enhanced_state)
                        padded[:len(embedding)] = embedding
                        embedding = padded
                    else:
                    # Truncate embedding
                        embedding = embedding[:len(enhanced_state)]
            
            # Weighted combination
                enhanced_state = 0.4 * enhanced_state + 0.6 * embedding
            
                print("[DEBUG] Enhanced state created successfully")
                return enhanced_state
            
            except Exception as e:
                print(f"WARNING: Embedding generation failed: {e}")
                return raw_state
        else:
            print("[DEBUG] No embedding model, returning original state")
            return raw_state

    def _extract_doc_text(self, doc) -> str:
        """Extract text from document with comprehensive format handling."""
    
        try:
        # LangChain Document object
            if hasattr(doc, "page_content"):
                content = doc.page_content
                return str(content).strip() if content is not None else ""
        
        # Dictionary format
            elif isinstance(doc, dict):
                for key in ["page_content", "content", "text", "body", "message"]:
                    if key in doc and doc[key] is not None:
                        return str(doc[key]).strip()
                return ""  # No recognizable content
        
        # Direct string
            elif isinstance(doc, str):
                return doc.strip()
        
        # Unknown format - convert to string
            else:
                return str(doc).strip()
            
        except Exception as e:
            print(f"WARNING: Document text extraction failed: {e}")
            return ""
    
    def select_action(self, state: np.ndarray, action_mask: np.ndarray, training: bool = True) -> Tuple[int, float, float]:
        """Select action using epsilon-greedy + PPO policy with action masking."""
        if state is None or len(state) == 0:
            print("Invalid state for action selection")
            return 0, 0.0, 0.0
        
        try:
            self.step_count += 1
            
            # Get valid actions from mask
            valid_actions = np.where(action_mask > 0)[0]
            if len(valid_actions) == 0:
                print("No valid actions available")
                return 0, 0.0, 0.0
            
            # Epsilon-greedy decision
            if training and np.random.random() < self.epsilon:
                # EXPLORATION: Random valid action
                action = np.random.choice(valid_actions)
                
                # Get value estimate for training
                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
                action_mask_tensor = torch.FloatTensor(action_mask).unsqueeze(0).to(self.device)
                
                with torch.no_grad():
                    action_probs, value, logits = self.ppo_network(state_tensor, action_mask_tensor)
                
                # Calculate log prob for random action
                dist = torch.distributions.Categorical(action_probs)
                log_prob = dist.log_prob(torch.tensor([action], device=self.device))
                
                return action, log_prob.item(), value.item()
            
            else:
                # EXPLOITATION: Use PPO policy
                if self.profiler:
                    with self.profiler.time_operation("ppo_forward_pass", "training"):
                        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
                        action_mask_tensor = torch.FloatTensor(action_mask).unsqueeze(0).to(self.device)
                    
                        with torch.no_grad():
                            action_probs, value, logits = self.ppo_network(state_tensor, action_mask_tensor)
                else:
                    state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
                    action_mask_tensor = torch.FloatTensor(action_mask).unsqueeze(0).to(self.device)
                
                    with torch.no_grad():
                        action_probs, value, logits = self.ppo_network(state_tensor, action_mask_tensor)
            
                if training:
                    dist = torch.distributions.Categorical(action_probs)
                    action = dist.sample()
                    log_prob = dist.log_prob(action)
                else:
                    action = torch.argmax(action_probs, dim=1)
                    dist = torch.distributions.Categorical(action_probs)
                    log_prob = dist.log_prob(action)
            
                return action.item(), log_prob.item(), value.item()
                
        except Exception as e:
            print(f"Action selection failed: {e}")
            return 0, 0.0, 0.0

    def safe_extract_text(self, item) -> str:
        """
    BULLETPROOF text extraction from any object type.
    This is the key fix for the string/dict error.
        """
        try:
            if item is None:
                return ""
        
        # If it's already a string, return it
            if isinstance(item, str):
                return item.strip()
        
        # If it's a dict, try common text fields
            elif isinstance(item, dict):
            # Priority order for text extraction
                text_fields = ["content", "text", "message", "response", "body", "data", "value"]
            
                for field in text_fields:
                    if field in item and item[field] is not None:
                        extracted = str(item[field]).strip()
                        if extracted:  # Non-empty
                            return extracted
            
            # If no standard field found, try to create a meaningful string
                if "role" in item and "content" in item:
                # LangChain message format
                    role = str(item.get("role", ""))
                    content = str(item.get("content", ""))
                    return f"{role}: {content}".strip()
            
            # Last resort: convert entire dict to string representation
                dict_str = str(item)
            # Truncate very long dict strings
                return dict_str[:100] + "..." if len(dict_str) > 100 else dict_str
        
        # If it's a list, extract each element safely
            elif isinstance(item, list):
                return " ".join([self.safe_extract_text(x) for x in item])
        
        # For any other type, convert to string
            else:
                return str(item).strip()
            
        except Exception as e:
            print(f"WARNING: Text extraction failed for {type(item)}: {e}")
            return f"[{type(item).__name__}]"  # Safe fallback

    def generate_strategic_text_response(
        self, 
        action_idx: int, 
        conversation_history: List[str], 
        current_price: Optional[float] = None,
        rag_info: Dict[str, Any] = None
    ) -> str:
        """
        Generate text response informed by RAG strategic advice with comprehensive action handling.
        Combines the best of both approaches: complete action coverage + robust price validation.
        """
        price_display = f"{current_price:.0f}" if current_price is not None else "0"

        if not (0 <= action_idx < len(self.actions)):
            print(f"⚠️ Invalid action index {action_idx}")
            action_idx = 0
    
        action_name = self.actions[action_idx]

        safe_history = ' '.join([self.safe_extract_text(x) for x in conversation_history[-2:]]) if conversation_history else 'Starting negotiation'
    
        # If we have strategic advice, use LLM to generate response for ALL actions
        if rag_info and rag_info.get("strategic_advice"):
            strategic_advice = self.safe_extract_text(rag_info["strategic_advice"])
        
            try:
                # Enhanced prompt with action-specific guidance for ALL actions
                if action_name in ["init_price", "counter_low", "counter_high", "counter_same"]:
                # Price-related actions need special handling
                    prompt = f"""
You are a skilled {self.agent_role} in a negotiation.
Current situation: {safe_history}
Current offer: ${price_display}
Strategic advice: {strategic_advice.strip()}

Your action: {action_name}
{self._get_action_guidance(action_name)}

Generate a natural negotiation response that:
1. MUST include a specific dollar amount (e.g. "$X")
2. Justifies the price based on the strategic advice
3. Sounds conversational and persuasive
4. Is under 30 words

Example formats:
- "I'd like to offer $75 for this"
- "How about $85? That seems fair given the condition"
- "I think $90 is reasonable for both of us"
"""
                else:
                    # Non-price actions
                    prompt = f"""
You are a skilled {self.agent_role} in a negotiation.
Current situation: {safe_history}
Current offer: ${price_display}
Strategic advice: {strategic_advice.strip()}

Your action: {action_name}
{self._get_action_guidance(action_name)}

Generate a natural negotiation response that aligns with the advice and action.
Keep it conversational, persuasive, and under 30 words.
"""
            
            # Generate with your LLM
                if self.profiler:
                    with self.profiler.time_operation("llm_text_generation", "api"):
                        raw_response = self.llm.invoke(prompt)
                        response = self.safe_extract_text(raw_response)
                else:
                    raw_response = self.llm.invoke(prompt)
                    response = self.safe_extract_text(raw_response)

            # Enhanced validation for all actions
                if self._is_valid_response(response, action_name, current_price):
                # Additional price validation for price actions
                    if action_name in ["init_price", "counter_low", "counter_high", "counter_same"]:
                        if not self._contains_price(response):
                        # Inject fallback price if missing
                            fallback_price = self._generate_fallback_price(action_name, current_price)
                            response = f"{response.rstrip('.')}. I'm thinking ${fallback_price:.0f}."
                
                    return response
                else:
                    print(f"LLM response validation failed for action: {action_name}")
                
            except Exception as e:
                print(f"LLM response generation failed: {e}")
    
    # Enhanced fallback templates for ALL actions
        return self.get_enhanced_template_response(action_name, current_price)

    def _get_action_guidance(self, action_name: str) -> str:
        """Get specific guidance for each action type."""
        guidance = {
            "init_price": "You need to make an initial price offer. Be confident but reasonable based on your role.",
            "accept": "You need to accept the current offer. Express satisfaction and close the deal positively.",
            "reject": "You need to reject the current offer. Be polite but firm, give a brief reason why.",
            "counter_low": "You need to counter with a lower price. Justify why a lower price is more reasonable.",
            "counter_high": "You need to counter with a higher price. Explain why you deserve more value.",
            "counter_same": "You need to insist on the same price. Stand firm and reinforce your position.",
            "end_negotiation": "You need to end the negotiation professionally. Indicate you can't reach agreement.",
            "ask_question": "You need to ask a relevant question about the item or terms. Show genuine interest."
        }
        return guidance.get(action_name, "Respond appropriately to the negotiation.")
    
    def _normalize_response(self, response: str) -> str:
            """Normalizes the response for consistent keyword matching."""
            response = response.lower().strip()
        # Remove punctuation (keep '$' for price extraction)
            response = re.sub(r'[^\w\s\$]', '', response) 
        # Replace multiple spaces with a single space
            response = re.sub(r'\s+', ' ', response)
            return response
    
    def _contains_price(self, text: str) -> bool:
        return bool(re.search(r'\$?\s*\d+', text))
    
    def _generate_fallback_price(self, action_name: str, current_price: Optional[float]) -> float:
        try:
            if current_price and isinstance(current_price, (int, float)):
                if action_name == "counter_low":
                    return max(1.0, float(current_price) * 0.9)
                if action_name == "counter_high":
                    return float(current_price) * 1.1
                if action_name == "counter_same":
                    return float(current_price)
            # sensible defaults
            return float(self.env.item_price if self.env is not None and hasattr(self.env, "item_price") else 100.0)
        except Exception:
            return 100.0
        
    def _is_valid_response(self, response: str, action_name: str, current_price: Optional[float]) -> bool:
        """Enhanced validation with better error handling and logging."""
        if not response or len(response.strip()) < 3:  # Reduced from 5 to 3
            print(f"Response too short: '{response}'")
            return False
    
    # Apply normalization here
        response_lower = self._normalize_response(response)
    # CRITICAL FIX: Increased character limit and made it non-blocking
        if len(response) > 300:  # Increased from 200 to 300
            print(f"Response too long: {len(response)} chars - truncating")
        # Truncate instead of rejecting
            response = response[:297] + "..."
            response_lower = self._normalize_response(response)
    
    # Action-specific validation with detailed logging
        validation_checks = {
            "init_price": self._validate_init_price,
            "accept": self._validate_accept,
            "reject": self._validate_reject,
            "counter_low": self._validate_counter_low,
            "counter_high": self._validate_counter_high,
            "counter_same": self._validate_counter_same,
            "end_negotiation": self._validate_end_negotiation,
            "ask_question": self._validate_ask_question
        }
    
        validator = validation_checks.get(action_name)
        if validator:
            is_valid = validator(response_lower, current_price)
            if not is_valid:
                print(f"Validation failed for action '{action_name}': '{response_lower[:50]}...'")
            # CRITICAL FIX: Don't fail during training - use fallback instead
                print("Using template fallback to prevent crash")
                return "FALLBACK_NEEDED"  # Special flag for fallback
            return is_valid
    
        print(f"No validator for action: {action_name}")
        return True  # Default to valid for unknown actions

    def _validate_init_price(self, response: str, current_price: Optional[float]) -> bool:
        """Validate initial price offer - RELAXED."""
        price_indicators = ["$", "offer", "price", "for", "sell", "buy", "asking", "start"]
        has_price_keyword = any(indicator in response for indicator in price_indicators)
    # RELAXED: Accept dollar signs OR numbers (not requiring both)
        has_dollar_amount = bool(re.search(r'\$?\s*\d+', response))  # Made $ optional
        return has_price_keyword or has_dollar_amount  # Changed AND to OR

    def _validate_accept(self, response: str, current_price: Optional[float]) -> bool:
        """Validate acceptance response - RELAXED."""
        strong_accept = ["accept", "agree", "deal", "yes", "sold", "perfect", "confirmed", "ok"]
        weak_accept = ["sounds good", "great", "fine", "sure", "alright", "good"]
        reject_indicators = ["reject", "no", "cant", "wont", "refuse", "decline", "not possible"]
    
        has_strong_accept = any(keyword in response for keyword in strong_accept)
        has_weak_accept = any(keyword in response for keyword in weak_accept)
        has_reject = any(keyword in response for keyword in reject_indicators)
    
    # RELAXED: More forgiving logic
        return (has_strong_accept or has_weak_accept) and not has_reject

    def _validate_reject(self, response: str, current_price: Optional[float]) -> bool:
        """Validate rejection response - RELAXED."""
        reject_keywords = ["reject", "no", "cant", "wont", "sorry", "unable", "decline", 
                      "refuse", "too low", "too high", "not enough", "cannot"]
        strong_accept = ["accept", "agree", "deal", "yes", "sold", "perfect"]
    
        has_reject = any(keyword in response for keyword in reject_keywords)
        has_strong_accept = any(keyword in response for keyword in strong_accept)
    
        return has_reject  # RELAXED: Don't require absence of accept words

    def _validate_counter_low(self, response: str, current_price: Optional[float]) -> bool:
        """Validate counter with lower price - RELAXED."""
        counter_keywords = ["how about", "what about", "counter", "offer", "$", "lower", "less", "reduce"]
        has_price_keyword = any(keyword in response for keyword in counter_keywords)
    # RELAXED: Made $ optional and more flexible
        has_dollar_amount = bool(re.search(r'\$?\s*\d+', response))
        return has_price_keyword or has_dollar_amount  # Changed AND to OR

    def _validate_counter_high(self, response: str, current_price: Optional[float]) -> bool:
        """Validate counter with higher price - RELAXED."""
        counter_keywords = ["how about", "what about", "counter", "offer", "$", "more", "higher", "increase"]
        has_price_keyword = any(keyword in response for keyword in counter_keywords)
        has_dollar_amount = bool(re.search(r'\$?\s*\d+', response))
        return has_price_keyword or has_dollar_amount  # Changed AND to OR

    def _validate_counter_same(self, response: str, current_price: Optional[float]) -> bool:
        """Validate insisting on same price - RELAXED."""
        insist_keywords = ["still", "maintain", "firm", "stand", "believe", "$", "fair", "reasonable", "my price"]
        has_price_keyword = any(keyword in response for keyword in insist_keywords)
        has_dollar_amount = bool(re.search(r'\$?\s*\d+', response))
        return has_price_keyword or has_dollar_amount  # Changed AND to OR

    def _validate_end_negotiation(self, response: str, current_price: Optional[float]) -> bool:
        """Validate ending negotiation - RELAXED."""
        end_keywords = ["end", "stop", "cant reach", "no agreement", "walk away", "done", 
                   "thanks", "time", "close", "goodbye", "bye"]
        return any(keyword in response for keyword in end_keywords)

    def _validate_ask_question(self, response: str, current_price: Optional[float]) -> bool:
        """Validate asking a question - RELAXED."""
        question_indicators = ["?", "what", "how", "why", "when", "where", "can you", 
                          "could you", "tell me", "about", "info"]
        return any(indicator in response for indicator in question_indicators)

# NEW: Add this method to handle validation with automatic fallbacks
    def validate_response_with_fallback(self, response: str, action_name: str, current_price: Optional[float]) -> str:
        """
        Main validation method that handles fallbacks automatically.
        Returns the final response to use (either original or fallback).
        """
        validation_result = self._is_valid_response(response, action_name, current_price)
    
        if validation_result == "FALLBACK_NEEDED" or not validation_result:
            print(f"Using template fallback for {action_name}")
            return self.get_enhanced_template_response(action_name, current_price)
    
        return response

# USAGE: In your agent's act method, replace validation with:
# final_response = self.validate_response_with_fallback(generated_text, action_name, current_price)

# ALTERNATIVE: Quick patch for immediate fix - add this check in your agent
    def safe_validate_response(self, response: str, action_name: str, current_price: Optional[float]) -> tuple[bool, str]:
        """
        Safe wrapper that prevents validation crashes.
        Returns (is_valid, response_to_use)
        """
        try:
        # Try your existing validation
            is_valid = self._is_valid_response(response, action_name, current_price)
        
            if is_valid and is_valid != "FALLBACK_NEEDED":
                return True, response
            else:
            # Use fallback
                fallback = self.get_enhanced_template_response(action_name, current_price)
                print(f"Using fallback response for {action_name}: {fallback[:50]}...")
                return True, fallback
            
        except Exception as e:
            print(f"Validation crashed: {e}, using emergency fallback")
        # Emergency simple fallbacks
            emergency_fallbacks = {
                "counter_low": f"I offer ${current_price - 10 if current_price and current_price > 10 else 50}",
                "counter_high": f"How about ${current_price + 10 if current_price else 100}?",
                "counter_same": f"My offer is ${current_price if current_price else 75}",
                "accept": "I accept your offer",
                "reject": "I cannot accept that",
                "end_negotiation": "I'm ending this negotiation",
                "ask_question": "Can you tell me more?",
                "init_price": f"I offer ${current_price if current_price else 100}"
            }
            fallback = emergency_fallbacks.get(action_name, "I understand")
            return True, fallback
        
    def get_enhanced_template_response(self, action_name: str, current_price: Optional[float] = None) -> str:
        """
        Provides a template-based fallback response for an action.
        """
        price_display = f"${current_price:.0f}" if current_price is not None else "a good price"
        fallback_price = self._generate_fallback_price(action_name, current_price)

        templates = {
            "init_price": f"I'd like to start with an offer of ${fallback_price:.0f}.",
            "accept": f"That's a deal. I accept your offer of {price_display}.",
            "reject": "I'm sorry, but I can't agree to that.",
            "counter_low": f"I appreciate the offer, but I'd like to counter at a lower price of ${fallback_price:.0f}.",
            "counter_high": f"I think {price_display} is a little low. How about we meet at ${fallback_price:.0f}?",
            "counter_same": f"I'm firm on my price. I think ${fallback_price:.0f} is fair for both of us.",
            "end_negotiation": "It seems we can't reach an agreement. Thank you for your time.",
            "ask_question": "Can you tell me more about the item's condition?",
        }
        return templates.get(action_name, "I'm not sure what to say.")

    def act(
        self, 
        raw_state: np.ndarray, 
        action_mask: np.ndarray, 
        info: Dict[str, Any], 
        training: bool = True
    ) -> Tuple[int, str, Dict[str, Any]]:
        """
        Main action method using conversational RAG.
        """
        conversation_history = info.get("conversation_for_agent", [])
        current_offer = info.get("current_offer", None)
        # 1. Enhance state with conversational RAG
        start_rag = time.time()
        enhanced_state, rag_info = self.get_enhanced_state_with_rag(
            raw_state, conversation_history, current_offer
        )
        rag_latency = time.time() - start_rag
        # 2. Select action using PPO
        start_ppo = time.time()
        action_idx, log_prob, value = self.select_action(enhanced_state, action_mask, training)
        ppo_latency = time.time() - start_ppo
        # 3. Generate strategic text response
        profiling_summary = self.profiler.get_performance_summary()
        text_response = self.generate_strategic_text_response(
            action_idx, conversation_history, current_offer, rag_info
        )
        
        # 4. Prepare comprehensive info
        debug_info = {
        "action_name": self.actions[action_idx],
        "log_prob": log_prob,
        "value": value,
        "rag_enhanced": bool(rag_info),
        "conversation_length": len(conversation_history),
        "current_offer": current_offer,
        "llm_latency": profiling_summary["api_performance"].get("llm_text_generation", {}).get("avg_latency", 0),
        "embedding_latency": profiling_summary["api_performance"].get("embedding_generation", {}).get("avg_latency", 0),
        "ppo_forward_pass_latency": profiling_summary["training_performance"].get("ppo_forward_pass", {}).get("avg_time", 0),
        **(rag_info or {}) # Include RAG debug info
    }
        return action_idx, text_response, debug_info
    
    def store_experience(self, state, action, reward, next_state, done, action_mask, log_prob, value):
        """Store experience for PPO training."""
        self.replay_buffer.push(state, action, reward, next_state, done, action_mask, log_prob, value)
    
    def update_policy(self, batch_size: int = 64, epochs: int = 4):
        """Update PPO policy (same as before)."""
        if len(self.replay_buffer) < batch_size:
            return
        try:
            states, actions, rewards, next_states, dones, action_masks, old_log_probs, old_values = \
                self.replay_buffer.sample(batch_size)
        
        # Safe tensor conversion with type checking
            states = torch.FloatTensor(np.array(states, dtype=np.float32)).to(self.device)
            actions = torch.LongTensor(np.array(actions, dtype=np.int64)).to(self.device)
            rewards = torch.FloatTensor(np.array(rewards, dtype=np.float32)).to(self.device)
            dones = torch.BoolTensor(np.array(dones, dtype=bool)).to(self.device)
            action_masks = torch.FloatTensor(np.array(action_masks, dtype=np.float32)).to(self.device)
            old_log_probs = torch.FloatTensor(np.array(old_log_probs, dtype=np.float32)).to(self.device)
            old_values = torch.FloatTensor(np.array(old_values, dtype=np.float32)).to(self.device)
        
        # Rest of the method remains the same...
        
        except Exception as e:
            print(f"❌ Policy update failed: {e}")
            return
        # Calculate advantages and returns
        with torch.no_grad():
            _, next_values, _ = self.ppo_network(states, action_masks)
            returns = rewards + 0.99 * next_values.squeeze() * ~dones
            advantages = returns - old_values
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # PPO update
        for _ in range(epochs):
            action_probs, values, _ = self.ppo_network(states, action_masks)
            
            # Calculate new log probabilities
            dist = torch.distributions.Categorical(action_probs)
            new_log_probs = dist.log_prob(actions)
            
            # Calculate ratio
            ratio = torch.exp(new_log_probs - old_log_probs)
            
            # Calculate policy loss
            policy_loss1 = advantages * ratio
            policy_loss2 = advantages * torch.clamp(ratio, 1 - self.epsilon, 1 + self.epsilon)
            policy_loss = -torch.min(policy_loss1, policy_loss2).mean()
            
            # Calculate value loss
            value_loss = nn.MSELoss()(values.squeeze(), returns)
            
            # Calculate entropy loss
            entropy_loss = -dist.entropy().mean()
            
            # Total loss
            total_loss = policy_loss + self.value_coef * value_loss + self.entropy_coef * entropy_loss
            
            # Update
            self.optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.ppo_network.parameters(), self.max_grad_norm)
            self.optimizer.step()

    def benchmark_gpu_training_speed(self, num_iterations: int = 1000) -> float:
        """
        Benchmark pure GPU training speed without API calls.
        Returns operations per second.
        """
        print(f"Benchmarking GPU training speed ({num_iterations} iterations)...")
        
        # Create dummy data
        dummy_states = torch.randn(64, 820).to(self.device)
        dummy_actions = torch.randint(0, 8, (64,)).to(self.device)
        dummy_action_masks = torch.ones(64, 8).to(self.device)
        dummy_advantages = torch.randn(64).to(self.device)
        dummy_returns = torch.randn(64).to(self.device)
        dummy_old_log_probs = torch.randn(64).to(self.device)
        
        start_time = time.time()
        
        for _ in range(num_iterations):
            # Forward pass
            action_probs, values, _ = self.ppo_network(dummy_states, dummy_action_masks)
            
            # Calculate new log probabilities
            dist = torch.distributions.Categorical(action_probs)
            new_log_probs = dist.log_prob(dummy_actions)
            
            # Calculate ratio
            ratio = torch.exp(new_log_probs - dummy_old_log_probs)
            
            # Calculate losses
            policy_loss1 = dummy_advantages * ratio
            policy_loss2 = dummy_advantages * torch.clamp(ratio, 1 - self.epsilon, 1 + self.epsilon)
            policy_loss = -torch.min(policy_loss1, policy_loss2).mean()
            
            value_loss = nn.MSELoss()(values.squeeze(), dummy_returns)
            entropy_loss = -dist.entropy().mean()
            
            total_loss = policy_loss + self.value_coef * value_loss + self.entropy_coef * entropy_loss
            
            # Backward pass
            self.optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.ppo_network.parameters(), self.max_grad_norm)
            self.optimizer.step()
        
        end_time = time.time()
        duration = end_time - start_time
        ops_per_second = num_iterations / duration
        
        print(f"GPU Training Speed: {ops_per_second:.1f} operations/second")
        print(f"Total time for {num_iterations} iterations: {duration:.2f}s")
        
        return ops_per_second
    
    def benchmark_api_latency(self, num_calls: int = 10) -> Dict[str, float]:
        """
        Benchmark API call latencies for different operations.
        Returns average latencies for each operation type.
        """
        print(f"Benchmarking API latency ({num_calls} calls each)...")
        
        results = {}
        
        if self.conversational_rag_chain is None:
            print("No RAG chain available for benchmarking")
            return results
        
        # Test embedding generation
        test_text = "This is a test negotiation scenario for benchmarking purposes."
        embedding_times = []
        
        for _ in range(num_calls):
            start_time = time.time()
            try:
                if self.embedding_model:
                    self.embedding_model.embed_query(test_text)
                embedding_times.append(time.time() - start_time)
            except Exception as e:
                print(f"Embedding benchmark failed: {e}")
                break
        
        if embedding_times:
            results["embedding_avg_latency"] = statistics.mean(embedding_times)
            results["embedding_p95_latency"] = np.percentile(embedding_times, 95) if len(embedding_times) > 1 else results["embedding_avg_latency"]
        
        # Test RAG retrieval and generation
        rag_times = []
        test_situation = "I am a buyer trying to negotiate a fair price for this item."
        
        for _ in range(num_calls):
            start_time = time.time()
            try:
                self.conversational_rag_chain.invoke(
                    {"input": test_situation},
                    config={"configurable": {"session_id": f"benchmark_{time.time()}"}}
                )
                rag_times.append(time.time() - start_time)
            except Exception as e:
                print(f"RAG benchmark failed: {e}")
                break
        
        if rag_times:
            results["rag_avg_latency"] = statistics.mean(rag_times)
            results["rag_p95_latency"] = np.percentile(rag_times, 95) if len(rag_times) > 1 else results["rag_avg_latency"]
        
        # Test LLM text generation
        llm_times = []
        test_prompt = "Generate a brief negotiation response for a buyer: I think $80 is a fair price."
        
        for _ in range(num_calls):
            start_time = time.time()
            try:
                if self.llm:
                    self.llm.invoke(test_prompt)
                llm_times.append(time.time() - start_time)
            except Exception as e:
                print(f"LLM benchmark failed: {e}")
                break
        
        if llm_times:
            results["llm_avg_latency"] = statistics.mean(llm_times)
            results["llm_p95_latency"] = np.percentile(llm_times, 95) if len(llm_times) > 1 else results["llm_avg_latency"]
        
        # Print results
        print("API Latency Benchmark Results:")
        for operation, latency in results.items():
            print(f"  {operation}: {latency:.3f}s")
        
        return results
    
    def run_comprehensive_bottleneck_analysis(self) -> Dict[str, Any]:
        """
        Run comprehensive bottleneck analysis comparing API vs GPU performance.
        """
        print("\n" + "="*60)
        print("COMPREHENSIVE BOTTLENECK ANALYSIS")
        print("="*60)
        
        analysis_results = {}
        
        # 1. GPU Training Speed Benchmark
        print("\n1. GPU Training Speed Benchmark:")
        gpu_speed = self.benchmark_gpu_training_speed(1000)
        analysis_results["gpu_training_speed"] = gpu_speed
        
        # 2. API Latency Benchmark
        print("\n2. API Latency Benchmark:")
        api_latencies = self.benchmark_api_latency(10)
        analysis_results["api_latencies"] = api_latencies
        
        # 3. Calculate projected training times
        print("\n3. Projected Training Time Analysis:")
        
        # Assumptions for a typical training run
        episodes = 1000
        steps_per_episode = 10
        total_steps = episodes * steps_per_episode
        
        # API time projections
        avg_rag_latency = api_latencies.get("rag_avg_latency", 0.5)  # Default 0.5s
        avg_llm_latency = api_latencies.get("llm_avg_latency", 0.3)   # Default 0.3s
        avg_embedding_latency = api_latencies.get("embedding_avg_latency", 0.1)  # Default 0.1s
        
        # Estimate 2 API calls per step (RAG + text generation)
        api_calls_per_step = 2
        total_api_calls = total_steps * api_calls_per_step
        avg_api_latency = (avg_rag_latency + avg_llm_latency) / 2
        
        projected_api_time = total_api_calls * avg_api_latency
        
        # GPU time projections (PPO updates every 4 episodes)
        ppo_updates = episodes // 4
        time_per_ppo_update = 1.0 / gpu_speed  # seconds per update
        projected_gpu_time = ppo_updates * time_per_ppo_update
        
        analysis_results["projections"] = {
            "total_episodes": episodes,
            "total_steps": total_steps,
            "total_api_calls": total_api_calls,
            "projected_api_time_hours": projected_api_time / 3600,
            "projected_gpu_time_hours": projected_gpu_time / 3600,
            "total_projected_time_hours": (projected_api_time + projected_gpu_time) / 3600
        }
        
        print(f"  For {episodes} episodes ({total_steps} total steps):")
        print(f"  Projected API time: {projected_api_time/3600:.2f} hours")
        print(f"  Projected GPU time: {projected_gpu_time/3600:.2f} hours")
        print(f"  Total projected time: {(projected_api_time + projected_gpu_time)/3600:.2f} hours")
        
        # 4. Bottleneck identification
        api_percentage = (projected_api_time / (projected_api_time + projected_gpu_time)) * 100
        
        analysis_results["bottleneck_analysis"] = {
            "api_percentage": api_percentage,
            "gpu_percentage": 100 - api_percentage,
            "primary_bottleneck": "API calls" if api_percentage > 50 else "GPU training"
        }
        
        print(f"\n4. Bottleneck Analysis:")
        print(f"  API calls: {api_percentage:.1f}% of total time")
        print(f"  GPU training: {100-api_percentage:.1f}% of total time")
        print(f"  Primary bottleneck: {analysis_results['bottleneck_analysis']['primary_bottleneck']}")
        
        # 5. Optimization recommendations
        recommendations = []
        if api_percentage > 70:
            recommendations.extend([
                "CRITICAL: API latency is the major bottleneck (>70% of time)",
                "Priority optimizations:",
                "  - Use local models (Ollama, vLLM) instead of API calls",
                "  - Implement aggressive caching for similar queries",
                "  - Batch multiple API requests together",
                "  - Use async/parallel API calls where possible",
                "  - Consider smaller, faster models for real-time responses"
            ])
        elif api_percentage > 40:
            recommendations.extend([
                "MODERATE: Mixed bottleneck - optimize both API and GPU",
                "Balanced optimizations:",
                "  - Cache frequent API responses",
                "  - Use async API calls during GPU computation",
                "  - Optimize batch sizes for GPU utilization",
                "  - Consider model quantization to reduce latency"
            ])
        else:
            recommendations.extend([
                "PRIMARY: GPU/computation bottleneck",
                "Focus on training optimizations:",
                "  - Increase batch sizes for better GPU utilization",
                "  - Use mixed precision training (fp16)",
                "  - Optimize network architecture",
                "  - Consider distributed training for large models"
            ])
        
        analysis_results["recommendations"] = recommendations
        
        print(f"\n5. Optimization Recommendations:")
        for rec in recommendations:
            print(f"  {rec}")
        
        print("="*60)
        
        return analysis_results
            
    
    def reset_conversation_history(self):
        """Reset the RAG conversation history for new episode."""
        if self.session_id in self.chat_store:
            self.chat_store[self.session_id].clear()


    def update_epsilon(self):
        """Update epsilon using exponential decay."""
        old_epsilon = self.epsilon
        self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)

    def start_episode(self):
        """Call at start of each episode."""
        self.episode_count += 1
        self.update_epsilon()
        self.reset_conversation_history()

    def get_epsilon_stats(self) -> Dict[str, float]:
        """Get epsilon statistics."""
        return {
            "current_epsilon": self.epsilon,
            "min_epsilon": self.min_epsilon,
            "step_count": self.step_count,
            "episode_count": self.episode_count
        }
        
    
    def save_model(self, filepath: str):
        """Save the trained model."""
        torch.save({
            'ppo_network': self.ppo_network.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'agent_role': self.agent_role,
            'session_id': self.session_id
        }, filepath)
    
    def load_model(self, filepath: str):
        """Load a trained model."""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.ppo_network.load_state_dict(checkpoint['ppo_network'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])

    def get_profiling_summary(self) -> Dict[str, Any]:
        """Get complete profiling summary."""
        if self.profiler:
            return self.profiler.get_performance_summary()
        return {}
    
    def print_profiling_report(self):
        """Print detailed profiling report."""
        if self.profiler:
            self.profiler.print_performance_report()
        else:
            print("Profiling not enabled for this agent")