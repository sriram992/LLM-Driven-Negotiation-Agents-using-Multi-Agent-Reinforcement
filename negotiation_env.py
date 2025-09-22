import functools
import gymnasium
from gymnasium import spaces
from pettingzoo import AECEnv
from pettingzoo.utils import wrappers, agent_selector
import ast
import re
import numpy as np
from typing import Dict, List, Optional, Tuple
from gymnasium.utils import seeding
from pettingzoo.utils.agent_selector import agent_selector as PettingZooAgentSelector



def env(render_mode=None, **kwargs):
    """
    Factory function for the negotiation environment.
    """
    internal_render_mode = render_mode if render_mode != "ansi" else "human"
    env = raw_env(render_mode=internal_render_mode, **kwargs)
    if render_mode == "ansi":
        env = wrappers.CaptureStdoutWrapper(env)
    env = wrappers.AssertOutOfBoundsWrapper(env)
    env = wrappers.OrderEnforcingWrapper(env)
    return env

class raw_env(AECEnv):
    """
    Enhanced two-player negotiation environment with:
    - Discrete action space for PPO compatibility
    - Action masking support
    - Intent detection
    - Price tracking
    - Better reward system aligned with your dataset
    """
    metadata = {"render_modes": ["human"], "name": "negotiation_rag_v1"}

    def __init__(self, render_mode=None, max_turns=10, initial_price=100.0, 
                 buyer_budget=80.0, seller_reserve=60.0):
        super().__init__()

        self.np_random = np.random.RandomState()
        self.possible_agents = ["buyer", "seller"]
        self.agent_name_mapping = dict(
            zip(self.possible_agents, list(range(len(self.possible_agents))))
        )
        
        # Negotiation parameters
        self.max_turns = max_turns
        self.initial_price = initial_price
        self.buyer_budget = buyer_budget  # Buyer's maximum willingness to pay
        self.seller_reserve = seller_reserve  # Seller's minimum acceptable price
        self.embedding_model = None  # Will be set externally
        self.retriever = None        # Will be set externally  
        
        self.obs_size = 64 
        # Define discrete actions (similar to your dataset's intents)
        self.actions = [
            "init_price",      # 0: Start with initial price offer
            "accept",          # 1: Accept current offer
            "reject",          # 2: Reject current offer
            "counter_low",     # 3: Counter with lower price
            "counter_high",    # 4: Counter with higher price
            "counter_same",    # 5: Counter with same price (insist)
            "end_negotiation", # 6: End negotiation without deal
            "ask_question",    # 7: Ask clarifying question
        ]
        
        self.num_actions = len(self.actions)

        
        # Action and observation spaces
        self._action_spaces = {
            agent: spaces.Discrete(self.num_actions) for agent in self.possible_agents
        }
        
        # Observation includes: conversation history, current price, turn number, agent role
         # 384 (text embedding) + 384 (retrieved context) + 16 (negotiation state) + 8 (price features) + 8 (action context) + 4 (constraints) + 16 (reserved)
        self._observation_spaces = {
            agent: spaces.Box(low=-np.inf, high=np.inf, shape=(self.obs_size,), dtype=np.float32)
            for agent in self.possible_agents
        }
        
        self.render_mode = render_mode


    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent):
        return spaces.Box(low=-np.inf, high=np.inf, shape=(self.obs_size,), dtype=np.float32)

    @functools.lru_cache(maxsize=None)
    def action_space(self, agent):
        return spaces.Discrete(self.num_actions)
    
    # Inside negotiation_env.py
    def set_external_components(self, embedding_model=None, retriever=None):
        """Method to set external components after initialization"""
        print("  - Inside set_external_components...")
        print(f"  - Embedding model provided: {embedding_model is not None}")
        print(f"  - Retriever provided: {retriever is not None}")

    # This is where the models are assigned. The error might be here.
        try:
            self.embedding_model = embedding_model
            self.retriever = retriever
            print("  - Components assigned successfully.")
        except Exception as e:
            print(f"❌ Error assigning components: {e}")
            raise
    def action_mask(self, agent: str) -> List[bool]:
        """
        IMPROVED action masking - less restrictive, more opportunities for deals.
        """
        mask = [True] * self.num_actions  # Start with all actions valid
        
        # Only restrict truly impossible actions
        if len(self.conversation_history) == 0:
            # First turn - only buyer starts, but seller can still end or ask
            if agent == "seller":
                mask[0] = False  # Only buyer can init_price
        
        # Budget/reserve constraints (only block if WAY over limits)
        if agent == "buyer" and self.current_offer:
            if self.current_offer > self.buyer_budget * 1.2:  # 20% buffer
                mask[1] = False  # Can't accept if way over budget
                
        if agent == "seller" and self.current_offer:
            if self.current_offer < self.seller_reserve * 0.8:  # 20% buffer
                mask[1] = False  # Can't accept if way below reserve
        
        return np.array(mask, dtype=bool)

    def _extract_price_from_text(self, text: str) -> Optional[float]:
        """
        IMPROVED price extraction with multiple patterns and fallbacks.
        """
        if not text or len(text.strip()) == 0:
            return None
            
        # Enhanced price patterns
        price_patterns = [
            r'\$\s*([0-9,]+\.?[0-9]*)\b',           # $50, $1,000, $50.50
            r'\b([0-9,]+\.?[0-9]*)\s*dollars?\b',   # 50 dollars
            r'offer\s+\$?\s*([0-9,]+\.?[0-9]*)\b', # offer 50, offer $50
            r'price\s+of\s+\$?\s*([0-9,]+\.?[0-9]*)\b', # price of 50
            r'asking\s+\$?\s*([0-9,]+\.?[0-9]*)\b', # asking 50
            r'thinking\s+\$?\s*([0-9,]+\.?[0-9]*)\b', # thinking 50
            r'pay\s+\$?\s*([0-9,]+\.?[0-9]*)\b',    # pay 50
            r'worth\s+\$?\s*([0-9,]+\.?[0-9]*)\b',  # worth 50
            r'about\s+\$?\s*([0-9,]+\.?[0-9]*)\b',  # about 50
            r'\b([0-9,]+\.?[0-9]*)\s*bucks?\b',     # 50 bucks
        ]
        
        text_lower = text.lower()
        for pattern in price_patterns:
            matches = re.findall(pattern, text_lower)
            if matches:
                try:
                    # Clean and convert first match
                    price_str = matches[0].replace(',', '').replace('$', '').strip()
                    price = float(price_str)
                    # Sanity check: reasonable price range
                    if 1.0 <= price <= 10000.0:
                        return price
                except (ValueError, IndexError):
                    continue
        
        return None



    def observe(self, agent: str) -> np.ndarray:
        """
        OPTIMIZED observe function with much smaller, focused observation space.
        Total: 64 dimensions (down from 820!)
        """
        try:
            components = []
            
            # ============================================================
            # 1. CORE NEGOTIATION STATE (20 dims) - Most important info
            # ============================================================
            
            # Normalize prices to 0-1 range
            price_range = max(1.0, self.buyer_budget - self.seller_reserve)
            current_offer_norm = (self.current_offer - self.seller_reserve) / price_range if self.current_offer else 0.0
            buyer_budget_norm = (self.buyer_budget - self.seller_reserve) / price_range
            seller_reserve_norm = 0.0  # Always 0 after normalization
            
            negotiation_state = np.array([
                # Current offer info (5 dims)
                current_offer_norm,  # Normalized current offer
                1.0 if self.current_offer else 0.0,  # Has current offer
                1.0 if agent == "buyer" else 0.0,  # Agent role
                1.0 if self.deal_reached else 0.0,  # Deal status
                float(len(self.conversation_history)) / float(self.max_turns),  # Progress ratio
                
                # Constraints (3 dims)
                buyer_budget_norm,  # Normalized buyer budget
                seller_reserve_norm,  # Normalized seller reserve
                float(self.initial_price) / 100.0,  # Normalized initial price
                
                # Price dynamics (6 dims)
                float(len(self.price_history)),  # Number of offers made
                self._get_price_trend(),  # Price trend (-1 to 1)
                self._get_price_volatility(),  # Price volatility (0 to 1)
                self._get_concession_rate(),  # How fast prices are changing
                self._get_deal_zone_position(),  # Position in viable deal zone
                self._get_pressure_level(agent),  # Urgency level for this agent
                
                # Recent actions (6 dims)
                float(self._count_recent_action("accept")),
                float(self._count_recent_action("reject")),
                float(self._count_recent_action("counter_low")),
                float(self._count_recent_action("counter_high")),
                float(self._count_recent_action("ask_question")),
                float(self._count_recent_action("end_negotiation")),
            ], dtype=np.float32)
            
            # Clamp to reasonable range
            negotiation_state = np.clip(negotiation_state, -5.0, 5.0)
            components.append(negotiation_state)
            
            # ============================================================
            # 2. SIMPLIFIED CONVERSATION FEATURES (20 dims)
            # ============================================================
            
            conversation_features = np.zeros(20, dtype=np.float32)
            
            if self.conversation_history:
                recent_turns = self.conversation_history[-5:]  # Last 5 turns
                
                # Basic conversation metrics
                conversation_features[0] = len(recent_turns) / 5.0  # Conversation density
                conversation_features[1] = self._get_agent_turn_ratio(agent)  # How much this agent talks
                conversation_features[2] = self._get_question_ratio()  # Questions vs statements
                conversation_features[3] = self._get_price_mention_ratio()  # Price discussions
                
                # Action patterns in recent turns
                for i, action_type in enumerate(["accept", "reject", "counter_low", "counter_high"]):
                    conversation_features[4 + i] = self._get_action_frequency(action_type, recent_turns)
                
                # Conversation flow indicators
                conversation_features[8] = self._get_back_and_forth_score()  # Healthy negotiation flow
                conversation_features[9] = self._get_agreement_progress()  # Moving toward agreement
                
                # Fill remaining with simple turn-based features
                for i in range(10, 20):
                    if i - 10 < len(recent_turns):
                        turn = recent_turns[i - 10]
                        conversation_features[i] = 1.0 if turn.get('agent') == agent else -1.0
            
            components.append(conversation_features)
            
            # ============================================================
            # 3. LIGHTWEIGHT RAG CONTEXT (16 dims) 
            # ============================================================
            
            rag_features = np.zeros(16, dtype=np.float32)
            
            if hasattr(self, 'retriever') and self.retriever and self.conversation_history:
                try:
                    # Simple query for retrieval
                    query = f"{agent} negotiation current offer {self.current_offer if self.current_offer else self.initial_price}"
                    
                    retrieved_docs = self.retriever.invoke(query)
                    
                    if retrieved_docs and len(retrieved_docs) > 0:
                        # Simple features from retrieved docs
                        rag_features[0] = 1.0  # RAG active
                        rag_features[1] = min(1.0, len(retrieved_docs) / 5.0)  # Number of docs
                        
                        # Extract simple features from docs
                        for i, doc in enumerate(retrieved_docs[:3]):
                            if hasattr(doc, 'page_content'):
                                content = doc.page_content.lower()
                                # Simple keyword matching
                                rag_features[2 + i * 4] = 1.0 if "deal" in content else 0.0
                                rag_features[3 + i * 4] = 1.0 if "accept" in content else 0.0
                                rag_features[4 + i * 4] = 1.0 if "reject" in content else 0.0
                                rag_features[5 + i * 4] = 1.0 if "price" in content else 0.0
                        
                except Exception as e:
                    print(f"RAG features failed: {e}")
            
            components.append(rag_features)
            
            # ============================================================
            # 4. RESERVED SPACE (8 dims) - For future expansion
            # ============================================================
            reserved = np.zeros(8, dtype=np.float32)
            components.append(reserved)
            
            # ============================================================
            # 5. COMBINE ALL COMPONENTS (Total: 64 dims)
            # ============================================================
            observation = np.concatenate(components)
            
            # Final safety checks
            observation = np.nan_to_num(observation, nan=0.0, posinf=5.0, neginf=-5.0)
            observation = np.clip(observation, -10.0, 10.0)
            
            assert len(observation) == self.obs_size, f"Observation size mismatch: {len(observation)} vs {self.obs_size}"
            
            return observation.astype(np.float32)
        
        except Exception as e:
            print(f"Error in observe: {e}")
            # Emergency fallback
            return np.zeros(self.obs_size, dtype=np.float32)

    # Helper methods for observation features
    def _get_price_trend(self) -> float:
        """Get price trend: -1 (decreasing) to 1 (increasing)."""
        if len(self.price_history) < 2:
            return 0.0
        recent = self.price_history[-3:]
        if len(recent) < 2:
            return 0.0
        
        trend = (recent[-1] - recent[0]) / max(1.0, recent[0])
        return np.clip(trend, -1.0, 1.0)
    
    def _get_price_volatility(self) -> float:
        """Get price volatility: 0 (stable) to 1 (very volatile)."""
        if len(self.price_history) < 2:
            return 0.0
        
        prices = np.array(self.price_history[-5:])
        if len(prices) < 2:
            return 0.0
        
        volatility = np.std(prices) / np.mean(prices) if np.mean(prices) > 0 else 0.0
        return np.clip(volatility, 0.0, 1.0)
    
    def _get_concession_rate(self) -> float:
        """How quickly prices are converging."""
        if len(self.price_history) < 3:
            return 0.0
        
        recent = self.price_history[-3:]
        price_range = abs(recent[0] - recent[-1])
        max_range = self.buyer_budget - self.seller_reserve
        
        return min(1.0, price_range / max(1.0, max_range))
    
    def _get_deal_zone_position(self) -> float:
        """Where current offer sits in the viable deal zone."""
        if not self.current_offer:
            return 0.0
        
        deal_zone_size = self.buyer_budget - self.seller_reserve
        if deal_zone_size <= 0:
            return 0.0
        
        position = (self.current_offer - self.seller_reserve) / deal_zone_size
        return np.clip(position, 0.0, 1.0)
    
    def _get_pressure_level(self, agent: str) -> float:
        """Calculate pressure level for agent (0 = no pressure, 1 = high pressure)."""
        time_pressure = len(self.conversation_history) / self.max_turns
        
        price_pressure = 0.0
        if self.current_offer and agent == "buyer":
            price_pressure = max(0.0, (self.current_offer - self.buyer_budget * 0.8) / (self.buyer_budget * 0.2))
        elif self.current_offer and agent == "seller":
            price_pressure = max(0.0, (self.seller_reserve * 1.2 - self.current_offer) / (self.seller_reserve * 0.2))
        
        return min(1.0, max(time_pressure, price_pressure))
    
    def _count_recent_action(self, action_type: str) -> float:
        """Count recent occurrences of action type."""
        if not self.intent_history:
            return 0.0
        
        recent_actions = self.intent_history[-5:]
        count = sum(1 for action in recent_actions if action == action_type)
        return min(1.0, count / 5.0)
    
    def _get_agent_turn_ratio(self, agent: str) -> float:
        """What fraction of recent turns were by this agent."""
        if not self.conversation_history:
            return 0.0
        
        recent_turns = self.conversation_history[-10:]
        agent_turns = sum(1 for turn in recent_turns if turn.get('agent') == agent)
        return agent_turns / len(recent_turns)
    
    def _get_question_ratio(self) -> float:
        """Ratio of questions vs statements in recent conversation."""
        if not self.conversation_history:
            return 0.0
        
        recent_turns = self.conversation_history[-10:]
        questions = sum(1 for turn in recent_turns if turn.get('action') == 'ask_question')
        return questions / len(recent_turns)
    
    def _get_price_mention_ratio(self) -> float:
        """How often prices are mentioned in conversation."""
        if not self.conversation_history:
            return 0.0
        
        recent_turns = self.conversation_history[-10:]
        price_mentions = sum(1 for turn in recent_turns if turn.get('price') is not None)
        return price_mentions / len(recent_turns)
    
    def _get_action_frequency(self, action_type: str, recent_turns: List[Dict]) -> float:
        """Frequency of specific action in recent turns."""
        if not recent_turns:
            return 0.0
        
        count = sum(1 for turn in recent_turns if turn.get('action') == action_type)
        return count / len(recent_turns)
    
    def _get_back_and_forth_score(self) -> float:
        """Score for healthy negotiation flow (alternating agents)."""
        if len(self.conversation_history) < 2:
            return 0.0
        
        recent_turns = self.conversation_history[-6:]
        alternations = 0
        
        for i in range(1, len(recent_turns)):
            if recent_turns[i].get('agent') != recent_turns[i-1].get('agent'):
                alternations += 1
        
        max_alternations = len(recent_turns) - 1
        return alternations / max_alternations if max_alternations > 0 else 0.0
    
    def _get_agreement_progress(self) -> float:
        """Score for progress toward agreement."""
        if len(self.price_history) < 2:
            return 0.0
        
        # Check if prices are converging
        recent_prices = self.price_history[-5:]
        if len(recent_prices) < 2:
            return 0.0
        
        # Calculate if the price range is narrowing
        early_range = max(recent_prices[:2]) - min(recent_prices[:2])
        late_range = max(recent_prices[-2:]) - min(recent_prices[-2:])
        
        if early_range == 0:
            return 1.0 if late_range == 0 else 0.0
        
        improvement = max(0.0, (early_range - late_range) / early_range)
        return min(1.0, improvement)

    def close(self):
        pass

    def _generate_negotiation_parameters(self):
        """Generate negotiation parameters with GUARANTEED viable deal zone."""
        # Step 1: Generate item price
        self.item_price = self.np_random.randint(50, 200)  # Smaller range for testing
        
        # Step 2: FORCE a viable deal zone
        # Create 20-40% gap between seller minimum and buyer maximum
        gap_percentage = self.np_random.uniform(0.2, 0.4)
        gap_amount = self.item_price * gap_percentage
        
        # Step 3: Set seller reserve (60-75% of item price)
        self.seller_reserve = int(self.item_price * self.np_random.uniform(0.6, 0.75))
        
        # Step 4: Set buyer budget (seller_reserve + gap)
        self.buyer_budget = int(self.seller_reserve + gap_amount)
        
        # Step 5: Validation and adjustment
        deal_zone_size = self.buyer_budget - self.seller_reserve
        
        if deal_zone_size <= 0:
            # Emergency fix
            self.seller_reserve = int(self.item_price * 0.6)
            self.buyer_budget = int(self.item_price * 1.1)
            deal_zone_size = self.buyer_budget - self.seller_reserve
        
        print(f"Generated negotiation: item=${self.item_price}, "
              f"buyer_budget=${self.buyer_budget}, seller_min=${self.seller_reserve}, "
              f"deal_zone=${deal_zone_size}")
        
        assert deal_zone_size > 0, f"Failed to create viable deal zone"

    def reset(self, seed=None, options=None):
        """Reset with improved initialization."""
        print("\n[OPTIMIZED ENV RESET] Starting reset...")
        
        try:
            # Initialize agents
            self.agents = self.possible_agents.copy()
            
            # Initialize PettingZoo attributes
            self.rewards = {agent: 0.0 for agent in self.agents}
            self._cumulative_rewards = {agent: 0.0 for agent in self.agents}
            self.terminations = {agent: False for agent in self.agents}
            self.truncations = {agent: False for agent in self.agents}
            self.infos = {agent: {} for agent in self.agents}
            
            # Initialize random state
            if seed is not None:
                self.np_random, _ = seeding.np_random(seed)
            elif not hasattr(self, 'np_random') or self.np_random is None:
                self.np_random = np.random.RandomState()
            
            # Initialize environment state
            self.current_step = 0
            self.conversation_history = []
            self.current_offer = None
            self.deal_reached = False
            self.final_price = None
            self.last_action = None
            self.price_history = []
            self.intent_history = []
            self.pending_action_entry = None
            
            # Generate viable parameters
            self._generate_negotiation_parameters()
            
            # Initialize agent selector
            self._agent_selector = PettingZooAgentSelector(self.agents)
            self.agent_selection = self._agent_selector.next()
            
            print(f"[OPTIMIZED ENV RESET] Completed successfully. Agent: {self.agent_selection}")
            
        except Exception as e:
            print(f"Reset failed: {e}")
            raise


    def step(self, action: int):
        """IMPROVED step function with better rewards."""
        if self.terminations[self.agent_selection] or self.truncations[self.agent_selection]:
            self._was_dead_step(action)
            return
        
        agent = self.agent_selection
        
        if not (0 <= action < self.num_actions):
            print(f"Invalid action {action} for agent {agent}")
            action = 6  # Default to end_negotiation
        
        action_name = self.actions[action]
        valid_actions = self.action_mask(agent)
        
        if not valid_actions[action]:
            print(f"Invalid masked action {action_name} for agent {agent}")
            # Find first valid action
            for i, valid in enumerate(valid_actions):
                if valid:
                    action = i
                    action_name = self.actions[action]
                    break
        
        # Create action entry
        action_entry = {
            "agent": agent,
            "action": action_name,
            "action_idx": action,
            "price": None,
            "text": None,
            "timestamp": len(self.conversation_history)
        }
        
        self.pending_action_entry = action_entry
        self.intent_history.append(action_name)
        
        # IMPROVED REWARD SYSTEM
        self.rewards = {agent: 0.0 for agent in self.agents}  # Reset rewards
        
        # =============================
        # DEAL ACCEPTANCE - Much better rewards
        # =============================
        if action_name == "accept" and self.current_offer is not None:
            self.deal_reached = True
            self.final_price = self.current_offer
            self.terminations = {agent: True for agent in self.agents}
            
            # Check if deal is actually viable
            if self.seller_reserve <= self.final_price <= self.buyer_budget:
                # SUCCESS! Both agents get substantial positive rewards
                deal_quality = self._calculate_deal_quality()
                
                # Base success reward
                base_reward = 10.0
                
                # Role-specific bonuses
                if agent == "buyer":
                    savings = self.buyer_budget - self.final_price
                    savings_bonus = (savings / (self.buyer_budget - self.seller_reserve)) * 5.0
                    self.rewards["buyer"] = base_reward + savings_bonus
                    self.rewards["seller"] = base_reward + (5.0 - savings_bonus)  # Complementary
                else:  # seller
                    profit = self.final_price - self.seller_reserve
                    profit_bonus = (profit / (self.buyer_budget - self.seller_reserve)) * 5.0
                    self.rewards["seller"] = base_reward + profit_bonus
                    self.rewards["buyer"] = base_reward + (5.0 - profit_bonus)  # Complementary
                
                # Efficiency bonus (fewer turns = better)
                efficiency_bonus = max(0, (self.max_turns - len(self.conversation_history)) / self.max_turns) * 2.0
                for a in self.agents:
                    self.rewards[a] += efficiency_bonus
                
                print(f"DEAL SUCCESS! Price: ${self.final_price:.0f}, Rewards: {self.rewards}")
            else:
                # Invalid deal accepted
                print(f"INVALID DEAL: price ${self.final_price:.0f} outside viable range")
                self.rewards = {agent: -5.0 for agent in self.agents}
        
        # =============================
        # NEGOTIATION CONTINUATION - Small step rewards
        # =============================
        elif action_name in ["counter_low", "counter_high", "counter_same"]:
            # Small positive reward for making counteroffers (keeps negotiation going)
            self.rewards[agent] = 0.2
            
            # Bonus for reasonable offers
            if self.current_offer and self.seller_reserve <= self.current_offer <= self.buyer_budget:
                self.rewards[agent] += 0.5
        
        elif action_name == "reject":
            # Small penalty for rejection, but not too harsh
            self.rewards[agent] = -0.1
            
        elif action_name == "ask_question":
            # Small positive for information gathering
            self.rewards[agent] = 0.1
        
        # =============================
        # NEGOTIATION FAILURE
        # =============================
        elif action_name == "end_negotiation":
            self.terminations = {agent: True for agent in self.agents}
            self.rewards = {agent: -3.0 for agent in self.agents}
            print("Negotiation ended without deal")
        
        # =============================
        # TIME LIMIT REACHED
        # =============================
        if len(self.conversation_history) >= self.max_turns:
            self.truncations = {agent: True for agent in self.agents}
            if not self.deal_reached:
                self.rewards = {agent: -2.0 for agent in self.agents}
                print("Time limit reached without deal")
        
        # Update infos
        self.infos = {
            agent: {
                "current_offer": self.current_offer,
                "deal_reached": self.deal_reached,
                "final_price": self.final_price,
                "conversation_length": len(self.conversation_history),
                "last_intent": action_name,
                "price_history": self.price_history.copy(),
                "intent_history": self.intent_history.copy(),
                "pending_action_entry": action_entry if agent == self.agent_selection else None,
                "conversation_for_agent": self.get_conversation_for_agent() or [],
                "viable_deal_zone": f"${self.seller_reserve:.0f} - ${self.buyer_budget:.0f}"
            } for agent in self.agents
        }
        
        # PettingZoo boilerplate
        self._cumulative_rewards[agent] = 0
        self.agent_selection = self._agent_selector.next()
        self._accumulate_rewards()

        if self.render_mode == "human":
            self.render()

    def _calculate_deal_quality(self) -> float:
        """Calculate how good the final deal is (0-1 scale)."""
        if not self.deal_reached or self.final_price is None:
            return 0.0

        # Deal zone boundaries
        low = float(self.seller_reserve)
        high = float(self.buyer_budget)
        if high <= low:
            return 0.0

        # 1) Fairness: closer to the midpoint is "fairer"
        mid = (low + high) / 2.0
        half_width = (high - low) / 2.0
        # distance 0 -> best, half_width -> worst (0)
        fairness = max(0.0, 1.0 - abs(self.final_price - mid) / max(1e-6, half_width))

        # 2) Efficiency: fewer turns is better
        turns = max(1, len(self.conversation_history))
        efficiency = max(0.0, 1.0 - (turns - 1) / max(1.0, float(self.max_turns)))

        # 3) Surplus utilization: how much of the zone we captured (closer to either boundary still OK)
        surplus = (self.final_price - low) / (high - low)
        surplus = np.clip(surplus, 0.0, 1.0)
        surplus_util = max(surplus, 1.0 - surplus) * 2.0 - 1.0  # map to [0,1], peaks near edges
        surplus_util = np.clip(surplus_util, 0.0, 1.0)

        # Weighted blend
        quality = 0.5 * fairness + 0.35 * efficiency + 0.15 * surplus_util
        return float(np.clip(quality, 0.0, 1.0))        

    def finalize_agent_action(self, agent: str, text_response: Optional[str]) -> bool:
        """
    Apply the agent's natural language response to environment state.
    - Attaches `text_response` to the pending action entry created in step().
    - Extracts a price (if any) from text and updates current_offer when appropriate.
    - Commits the action into conversation history.
    """
        if self.pending_action_entry is None:
        # Nothing to finalize; safe no-op
            return False

        entry = self.pending_action_entry
        entry["text"] = (text_response or "").strip() if text_response else None

    # Try to parse a price from text
        parsed_price = self._extract_price_from_text(entry["text"]) if entry["text"] else None

    # Update current_offer based on the intent + parsed price
        action_name = entry["action"]

    # Helper: clamp price into a reasonable band around item price to avoid wild outliers
        def _safe_price(p: float) -> float:
            if p is None:
                return None
        # Keep price within [0.25x, 2.0x] of item price to avoid exploding values
            lo = max(1.0, 0.25 * float(self.item_price))
            hi = 2.0 * float(self.item_price)
            return float(np.clip(p, lo, hi))

        if action_name == "init_price":
        # If the agent suggests a price, use it; else default to item price as opening
            offer = _safe_price(parsed_price if parsed_price is not None else float(self.item_price))
            self.current_offer = offer
            entry["price"] = offer
            self.price_history.append(offer)

        elif action_name in ["counter_low", "counter_high", "counter_same"]:
        # If a price is provided in text, we respect it. Otherwise, heuristic counter.
            if parsed_price is not None:
                offer = _safe_price(parsed_price)
            else:
            # Heuristic: move 15% toward the agent's favorable side from the last known anchor
                anchor = self.current_offer if self.current_offer is not None else float(self.item_price)
                if agent == "buyer":
                # Buyer prefers lower prices
                    target = float(self.seller_reserve) if action_name != "counter_high" else anchor
                    step = 0.15 if action_name == "counter_low" else (0.0 if action_name == "counter_same" else -0.15)
                    offer = anchor + step * (target - anchor)
                else:  # seller
                # Seller prefers higher prices
                    target = float(self.buyer_budget) if action_name != "counter_low" else anchor
                    step = 0.15 if action_name == "counter_high" else (0.0 if action_name == "counter_same" else -0.15)
                    offer = anchor + step * (target - anchor)

                offer = _safe_price(offer)

            self.current_offer = offer
            entry["price"] = offer
            self.price_history.append(offer)

        elif action_name in ["accept", "reject", "ask_question", "end_negotiation"]:
        # No price change; still record any parsed price for analytics
            entry["price"] = parsed_price

    # Commit to conversation history
        self.conversation_history.append(entry)

    # Clear pending entry
        self.pending_action_entry = None
        return True


    def get_conversation_for_agent(self, limit: int = 20) -> List[Dict]:
        """
        Returns a truncated view of the conversation for info/debugging.
        Each entry: {agent, action, price, text, timestamp}
        """
        if not self.conversation_history:
            return []
        return self.conversation_history[-limit:].copy()

    def state(self) -> Optional[np.ndarray]:
        """
        Optional global state for MARL algorithms that use a centralized critic.
        Here we concat buyer and seller observations and clip to a fixed size.
        """
        try:
            obs_b = self.observe("buyer")
            obs_s = self.observe("seller")
            state_vec = np.concatenate([obs_b, obs_s]).astype(np.float32)
            state_vec = np.nan_to_num(state_vec, nan=0.0, posinf=5.0, neginf=-5.0)
            return state_vec
        except Exception:
            return None

    def render(self):
        if self.render_mode != "human":
            return
        last = self.conversation_history[-1] if self.conversation_history else None
        print("\n--- NEGOTIATION RENDER ---")
        print(f" Item Price: ${self.item_price}")
        print(f" Buyer Budget: ${self.buyer_budget} | Seller Min: ${self.seller_reserve}")
        print(f" Current Offer: {('$' + str(int(self.current_offer))) if self.current_offer else 'None'}")
        print(f" Deal Reached: {self.deal_reached} | Final Price: {self.final_price}")
        if last:
            print(f" Last -> Agent: {last.get('agent')}, Action: {last.get('action')}, "
                  f"Price: {last.get('price')}, Text: {last.get('text')}")
        print(f" Turns: {len(self.conversation_history)}/{self.max_turns}")
        print(f" Price History: {self.price_history}")
        print(f" Intent History: {self.intent_history}")
        print("---------------------------")

    def get_negotiation_context(self) -> Dict:
        """
        Get current negotiation context for retrieval.
        Use this with your retriever to find similar negotiations.
        """
        return {
            "conversation_history": self.conversation_history,
            "intent_history": self.intent_history,
            "price_history": self.price_history,
            "current_offer": self.current_offer,
            "turn_count": len(self.conversation_history)
            }