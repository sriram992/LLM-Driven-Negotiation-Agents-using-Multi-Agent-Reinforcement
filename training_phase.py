#!/usr/bin/env python3
"""
Complete Training Loop for Enhanced RAG Negotiation Agent
Integrates PPO reinforcement learning with conversational RAG for negotiation
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from collections import defaultdict, deque
import json
import os
from datetime import datetime
import random
from typing import Dict, List, Tuple, Any
import wandb  # Optional for experiment tracking
import time
import traceback

# Import your custom classes
from enhanced_rag_agent import ConversationalRAGAgent,PerformanceProfiler
from negotiation_env import env as negotiation_env

class NegotiationTrainer:
    """
    Complete training system for RAG-enhanced negotiation agents.
    """
    
    def __init__(
        self,
        retriever,
        embedding_model, 
        llm_model,
        num_episodes: int = 2000,
        max_steps_per_episode: int = 20,
        save_interval: int = 100,
        eval_interval: int = 50,
        log_interval: int = 10,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        enable_profiling: bool = True
    ):
        self.retriever = retriever
        self.embedding_model = embedding_model
        self.llm_model = llm_model
        self.num_episodes = num_episodes
        self.max_steps_per_episode = max_steps_per_episode
        self.save_interval = save_interval
        self.eval_interval = eval_interval
        self.log_interval = log_interval
        self.device = device
        self.enable_profiling = enable_profiling,
        results_dir: str = None
        
        # Training metrics
        self.training_metrics = defaultdict(list)
        self.episode_rewards = defaultdict(list)
        self.success_rates = []
        
        self.performance_metrics = defaultdict(list)
        # Best model tracking
        self.best_success_rate = 0.0
        self.best_models = {}
        
        print("🚀 NegotiationTrainer initialized")
        if results_dir is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.results_dir = f"training_results_{timestamp}"
        else:
            self.results_dir = results_dir
            
        os.makedirs(self.results_dir, exist_ok=True)
        print(f"📁 Results directory: {self.results_dir}")
    
    def create_environment(self) -> Any:
        try:
            env = negotiation_env()
        
        # Verify environment is properly initialized
            env.reset()
            if not hasattr(env, "agents") or len(env.agents) == 0:
                raise ValueError("Environment reset did not initialize agents")
            
            if hasattr(env, 'set_external_components'):
                env.set_external_components(
                    embedding_model=self.embedding_model,
                    retriever=self.retriever
                )
            print("✅ Environment created and configured")
            return env
        
        except Exception as e:
            print(f"Environment creation failed: {e}")
            raise RuntimeError(f"Failed to create environment: {e}")
    
    def create_agents(self) -> Dict[str, ConversationalRAGAgent]:
        """Create and initialize both buyer and seller agents."""
        try:
            agents = {
                role: ConversationalRAGAgent(
                    agent_role=role,
                    state_dim=64,  # Fixed: Match the environment's obs_size
                    action_dim=8,
                    retriever=self.retriever,
                    embedding_model=self.embedding_model,
                    llm_model=self.llm_model,
                    learning_rate=3e-4,
                    device=self.device,
                    enable_profiling=self.enable_profiling,
                )
                for role in ["buyer", "seller"]
            }
            print("✅ Both agents created successfully")
            return agents
        except Exception as e:
            print(f"❌ Agent creation failed: {e}")
            raise

    def run_initial_bottleneck_analysis(self, agents: Dict[str, ConversationalRAGAgent]) -> Dict[str, Any]:
        """
        Run comprehensive bottleneck analysis before training begins.
        """
        print("\n" + "="*60)
        print("PRE-TRAINING BOTTLENECK ANALYSIS")
        print("="*60)
        
        # Run analysis with buyer agent (seller would give similar results)
        buyer_agent = agents["buyer"]
        analysis_results = buyer_agent.run_comprehensive_bottleneck_analysis()
        
        # Store results for later comparison
        self.initial_bottleneck_analysis = analysis_results
        
        return analysis_results
    
    def run_single_episode(
        self, env: Any, agents: Dict[str, ConversationalRAGAgent], episode_num: int, training: bool = True
    ) -> Dict[str, Any]:
        """Run a single negotiation episode."""
        episode_start_time = time.time()
        api_time_this_episode = 0.0
        training_time_this_episode = 0.0


        if training:
            for agent in agents.values():
                agent.start_episode()

        try:
            env.reset()
            observations = {agent: np.array(env.observe(agent), dtype=np.float32) for agent in env.agents}
            infos = env.infos
        except Exception as e:
            print(f"❌ Critical error during env.reset(): {e}")
            return self._create_failed_episode_data(episode_num)

        # Reset agent conversation histories
        for agent in agents.values():
            agent.reset_conversation_history()

        agent_experiences = {name: [] for name in agents.keys()}
        episode_data = {
            "episode_num": episode_num,
            "conversation": [],
            "rewards": defaultdict(float),
            "actions_taken": defaultdict(list),
            "deal_reached": False,
            "final_price": None,
            "total_turns": 0,
        }

        step_count = 0
        max_steps = self.max_steps_per_episode

        while step_count < max_steps and not all(env.terminations.values()) and not all(env.truncations.values()):
            current_agent_name = env.agent_selection
            current_agent = agents[current_agent_name]

            current_state = observations[current_agent_name]
            action_mask = env.action_mask(current_agent_name)
            current_info = infos.get(current_agent_name, {})

            # Agent takes action
            try:
                action_idx, text_response, debug_info = current_agent.act(
                    raw_state=current_state, action_mask=action_mask, info=current_info, training=training
                )
            except Exception as e:
                print(f"❌ Agent action failed for {current_agent_name}: {e}")
                break

            # Track timing
            api_time_this_episode += debug_info.get("llm_latency", 0) + debug_info.get("embedding_latency", 0)
            training_time_this_episode += debug_info.get("ppo_forward_pass_latency", 0)

            # Environment step
            try:
                env.step(action_idx)
                env.finalize_agent_action(current_agent_name, text_response)
            except Exception as e:
                print(f"❌ Environment step failed: {e}")
                break

            # Get next observations
            next_observations = {
                agent_name: np.array(env.observe(agent_name), dtype=np.float32) for agent_name in env.agents
            }
            next_infos = env.infos.copy()

            # Store experience for training
            if training:
                reward = env.rewards.get(current_agent_name, 0.0)
                done = env.terminations.get(current_agent_name, False) or env.truncations.get(current_agent_name, False)
                
                agent_experiences[current_agent_name].append({
                    "state": current_state.copy(),
                    "action": action_idx,
                    "action_mask": action_mask.copy(),
                    "log_prob": debug_info.get("log_prob", 0.0),
                    "value": debug_info.get("value", 0.0),
                    "reward": reward,
                    "next_state": next_observations.get(current_agent_name, np.zeros(env.obs_size, dtype=np.float32)),
                    "done": done,
                })

            # Record episode data
            episode_data["conversation"].append({
                "agent": current_agent_name,
                "action": debug_info.get("action_name", "unknown"),
                "text": text_response,
                "price": env.current_offer,
                "reward": env.rewards.get(current_agent_name, 0.0),
                "rag_enhanced": debug_info.get("rag_enhanced", False),
            })
            
            episode_data["rewards"][current_agent_name] += env.rewards.get(current_agent_name, 0.0)
            episode_data["actions_taken"][current_agent_name].append(debug_info.get("action_name", "unknown"))

            # Update for next iteration
            observations = next_observations
            infos = next_infos
            step_count += 1

        # Finalize episode data
        episode_data["total_turns"] = len(episode_data["conversation"])
        episode_data["deal_reached"] = getattr(env, "deal_reached", False)
        episode_data["final_price"] = getattr(env, "final_price", None)
        episode_data["timing_data"] = {
            "episode_duration_sec": time.time() - episode_start_time,
            "api_time_sec": api_time_this_episode,
            "compute_time_sec": training_time_this_episode,
        }

        # Store experiences for training
        if training:
            for agent_name, experiences in agent_experiences.items():
                for exp in experiences:
                    try:
                        agents[agent_name].store_experience(
                            exp["state"], exp["action"], exp["reward"], exp["next_state"],
                            exp["done"], exp["action_mask"], exp["log_prob"], exp["value"]
                        )
                    except Exception as e:
                        print(f"⚠️ Failed to store experience for {agent_name}: {e}")

        return episode_data

    
    def _create_failed_episode_data(self, episode_num: int) -> Dict[str, Any]:
        """Create episode data structure for failed episodes."""
        return {
            "episode_num": episode_num,
            "deal_reached": False,
            "total_turns": 0,
            "rewards": defaultdict(float),
            "conversation": [],
            "final_price": None,
            "timing_data": {"episode_duration_sec": 0, "api_time_sec": 0, "compute_time_sec": 0},
            "actions_taken": defaultdict(list),
        }
    

    def train_agents(self, agents: Dict[str, ConversationalRAGAgent], update_frequency: int = 4):
        """Update agent policies using PPO."""
        print("🔄 Training agent policies...")
        training_start = time.time()
        
        for agent_name, agent in agents.items():
            if len(agent.replay_buffer) >= 32:
                try:
                    agent.update_policy(batch_size=64, epochs=4)
                    print(f"  ✅ {agent_name} policy updated")
                except Exception as e:
                    print(f"  ❌ {agent_name} training failed: {e}")
            else:
                print(f"  ⏳ {agent_name} needs more experience (buffer: {len(agent.replay_buffer)})")
        
        training_time = time.time() - training_start
        self.performance_metrics["agent_training_time"].append(training_time)

    def evaluate_agents(self, agents: Dict[str, ConversationalRAGAgent], num_eval_episodes: int = 20) -> Dict[str, Any]:
        """Evaluate agents without training updates."""
        print(f"\n📊 Evaluating agents over {num_eval_episodes} episodes...")
    
        env = self.create_environment()
        eval_results = []
    
        for episode in range(num_eval_episodes):
            episode_data = self.run_single_episode(env, agents, episode, training=False)
            eval_results.append(episode_data)
    
    # Calculate metrics
        success_rate = sum(1 for ep in eval_results if ep["deal_reached"]) / len(eval_results)
        avg_buyer_reward = np.mean([ep["rewards"]["buyer"] for ep in eval_results])
        avg_seller_reward = np.mean([ep["rewards"]["seller"] for ep in eval_results])
        avg_turns = np.mean([ep["total_turns"] for ep in eval_results])
    
        successful_episodes = [ep for ep in eval_results if ep["deal_reached"]]
        if successful_episodes:
            avg_final_price = np.mean([ep["final_price"] for ep in successful_episodes])
            price_display = f"${avg_final_price:.0f}"
        else:
            avg_final_price = 0.0
            price_display = "N/A"
    
        results = {
            "success_rate": success_rate,
            "avg_buyer_reward": avg_buyer_reward,
            "avg_seller_reward": avg_seller_reward,
            "avg_turns": avg_turns,
            "avg_final_price": avg_final_price,
            "total_episodes": num_eval_episodes,
            "successful_deals": len(successful_episodes)
        }
    
        print(f"📈 Evaluation Results:")
        print(f"  Success Rate: {success_rate:.2%}")
        print(f"  Avg Final Price: ${avg_final_price:.0f}")
        print(f"  Avg Turns: {avg_turns:.1f}")
        print(f"  Buyer Reward: {avg_buyer_reward:.2f}")
        print(f"  Seller Reward: {avg_seller_reward:.2f}")
    
        return results
    
    def save_checkpoint(self, agents: Dict[str, ConversationalRAGAgent], episode: int, metrics: Dict[str, Any]):
        """Save model checkpoint and training metrics."""
        checkpoint_dir = os.path.join(self.results_dir, f"checkpoint_ep{episode}")
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        # Save agent models
        for agent_name, agent in agents.items():
            model_path = os.path.join(checkpoint_dir, f"{agent_name}_model.pth")
            agent.save_model(model_path)
        
        # Save metrics
        metrics_path = os.path.join(checkpoint_dir, "metrics.json")
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        
        print(f"💾 Checkpoint saved at episode {episode}")

    def plot_training_progress(self, save_path: str = None):
        """Plot training progress charts."""
        if not self.success_rates:
            print("⚠️ No training data to plot")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Training Progress', fontsize=16)
        
        # Success rate over time
        axes[0, 0].plot(self.success_rates)
        axes[0, 0].set_title('Success Rate')
        axes[0, 0].set_xlabel('Evaluation Interval')
        axes[0, 0].set_ylabel('Success Rate')
        axes[0, 0].grid(True)
        
        # Episode rewards
        if self.episode_rewards["buyer"]:
            axes[0, 1].plot(self.episode_rewards["buyer"], label='Buyer', alpha=0.7)
        if self.episode_rewards["seller"]:
            axes[0, 1].plot(self.episode_rewards["seller"], label='Seller', alpha=0.7)
        axes[0, 1].set_title('Episode Rewards')
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].set_ylabel('Reward')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Performance metrics
        if self.performance_metrics["api_time_per_episode"]:
            axes[1, 0].plot(self.performance_metrics["api_time_per_episode"], label='API Time')
        if self.performance_metrics["training_time_per_episode"]:
            axes[1, 0].plot(self.performance_metrics["training_time_per_episode"], label='Training Time')
        axes[1, 0].set_title('Performance Metrics')
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Time (seconds)')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
        
        # Average negotiation length
        if self.training_metrics["negotiation_length"]:
            axes[1, 1].plot(self.training_metrics["negotiation_length"])
        axes[1, 1].set_title('Negotiation Length')
        axes[1, 1].set_xlabel('Episode')
        axes[1, 1].set_ylabel('Number of Turns')
        axes[1, 1].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"📊 Training plots saved to {save_path}")
        else:
            plt.savefig(os.path.join(self.results_dir, "training_progress.png"), dpi=300, bbox_inches='tight')
        
        plt.show()

    def main_training_loop(self, experiment_name: str = "rag_negotiation", use_wandb: bool = False) -> Dict[str, ConversationalRAGAgent]:
        """Main training loop with comprehensive logging and evaluation."""
        print("🎯 Starting main training loop...")
        
        # Initialize wandb if requested
        if use_wandb:
            try:
                import wandb
                wandb.init(project="rag-negotiation", name=experiment_name)
            except ImportError:
                print("⚠️ wandb not available, skipping online logging")
                use_wandb = False
        
        # Create environment and agents
        env = self.create_environment()
        agents = self.create_agents()
        
        # Training loop
        total_start_time = time.time()
        
        for episode in range(self.num_episodes):
            episode_start_time = time.time()
            
            try:
                # Run episode
                episode_data = self.run_single_episode(env, agents, episode, training=True)
                
                # Record metrics
                self._record_episode_metrics(episode_data)
                
                # Train agents periodically
                if episode > 0 and episode % 4 == 0:  # Train every 4 episodes
                    train_start = time.time()
                    self.train_agents(agents)
                    train_time = time.time() - train_start
                    self.performance_metrics["agent_training_time"].append(train_time)
                
                # Evaluation
                if episode > 0 and episode % self.eval_interval == 0:
                    eval_results = self.evaluate_agents(agents, num_eval_episodes=20)
                    self.success_rates.append(eval_results["success_rate"])
                    
                    # Save best model
                    if eval_results["success_rate"] > self.best_success_rate:
                        self.best_success_rate = eval_results["success_rate"]
                        self.best_models = {name: agent.ppo_network.state_dict().copy() for name, agent in agents.items()}
                        print(f"🏆 New best success rate: {self.best_success_rate:.2%}")
                    
                    # Log to wandb
                    if use_wandb:
                        wandb.log({
                            "eval/success_rate": eval_results["success_rate"],
                            "eval/avg_buyer_reward": eval_results["avg_buyer_reward"],
                            "eval/avg_seller_reward": eval_results["avg_seller_reward"],
                            "eval/avg_turns": eval_results["avg_turns"],
                            "episode": episode
                        })
                
                # Save checkpoint
                if episode > 0 and episode % self.save_interval == 0:
                    metrics_snapshot = {
                        "episode": episode,
                        "success_rates": self.success_rates,
                        "training_metrics": dict(self.training_metrics),
                        "performance_metrics": dict(self.performance_metrics),
                        "best_success_rate": self.best_success_rate
                    }
                    self.save_checkpoint(agents, episode, metrics_snapshot)
                
                # Progress logging
                if episode % self.log_interval == 0:
                    episode_time = time.time() - episode_start_time
                    total_time = time.time() - total_start_time
                    
                    final_price = episode_data.get('final_price')
                    price_display = f"${final_price:.0f}" if final_price is not None else "N/A"

                    epsilon_stats = agents["buyer"].get_epsilon_stats()
                    print(f"\n📍 Episode {episode}/{self.num_episodes}")
                    print(f"  Deal: {'✅' if episode_data['deal_reached'] else '❌'} | "
                          f"Price: {price_display} | "
                          f"Turns: {episode_data['total_turns']}")
                    print(f"  Rewards: Buyer={episode_data['rewards']['buyer']:.2f}, "
                          f"Seller={episode_data['rewards']['seller']:.2f}")
                    print(f"  Epsilon: {epsilon_stats['current_epsilon']:.3f} | "
                          f"Steps: {epsilon_stats['step_count']}")
                    print(f"  Time: {episode_time:.2f}s | Total: {total_time/60:.1f}min")
                    
                    if self.success_rates:
                        print(f"  Success Rate (last eval): {self.success_rates[-1]:.2%}")
                
            except Exception as e:
                print(f"❌ Episode {episode} failed: {e}")
                traceback.print_exc()
                continue
        
        # Final evaluation
        print("\n🏁 Training complete! Running final evaluation...")
        final_eval = self.evaluate_agents(agents, num_eval_episodes=100)
        
        # Save final results
        final_results = {
            "training_config": {
                "num_episodes": self.num_episodes,
                "device": self.device,
                "enable_profiling": self.enable_profiling
            },
            "final_evaluation": final_eval,
            "training_metrics": dict(self.training_metrics),
            "performance_metrics": dict(self.performance_metrics),
            "success_rates": self.success_rates,
            "best_success_rate": self.best_success_rate
        }
        
        results_path = os.path.join(self.results_dir, "final_results.json")
        with open(results_path, 'w') as f:
            json.dump(final_results, f, indent=2)
        
        # Plot training progress
        self.plot_training_progress()
        
        # Performance profiling summary
        if self.enable_profiling:
            print("\n📊 Performance Profiling Summary:")
            for agent in agents.values():
                agent.print_profiling_report()
        
        if use_wandb:
            wandb.finish()
        
        print(f"\n✅ Training completed successfully!")
        print(f"📁 Results saved to: {self.results_dir}")
        
        return agents


    def _record_episode_metrics(self, episode_data: Dict[str, Any]):
        """Record metrics from completed episode."""
        # Basic metrics
        self.training_metrics["deal_success"].append(int(episode_data["deal_reached"]))
        self.training_metrics["negotiation_length"].append(episode_data["total_turns"])
        self.training_metrics["final_price"].append(episode_data.get("final_price", 0))
        
        # Agent rewards
        for agent_name in ["buyer", "seller"]:
            reward = episode_data["rewards"].get(agent_name, 0.0)
            self.episode_rewards[agent_name].append(reward)
            self.training_metrics[f"{agent_name}_reward"].append(reward)
        
        # Performance metrics
        timing_data = episode_data.get("timing_data", {})
        self.performance_metrics["episode_duration"].append(timing_data.get("episode_duration_sec", 0))
        self.performance_metrics["api_time_per_episode"].append(timing_data.get("api_time_sec", 0))
        self.performance_metrics["training_time_per_episode"].append(timing_data.get("compute_time_sec", 0))
        
        # Action diversity metrics
        for agent_name in ["buyer", "seller"]:
            actions = episode_data["actions_taken"].get(agent_name, [])
            unique_actions = len(set(actions)) if actions else 0
            self.training_metrics[f"{agent_name}_action_diversity"].append(unique_actions)


# ===================================================================
# STEP-BY-STEP TRAINING EXECUTION
# ===================================================================

def run_complete_training_pipeline(
    retriever,
    embedding_model,
    llm_model,
    num_episodes: int = 300,
    experiment_name: str = "rag_negotiation_v1"
    ):
    """
    Complete training pipeline with step-by-step execution.
    
    EXECUTION STEPS:
    1. Initialize trainer with your RAG components
    2. Run main training loop (includes periodic evaluation and checkpointing)
    3. Return trained agents ready for deployment
    """
    
    print("🚀 STARTING COMPLETE RAG NEGOTIATION TRAINING PIPELINE")
    print("=" * 60)
    
    # STEP 1: Initialize trainer
    print("STEP 1: Initializing trainer...")
    trainer = NegotiationTrainer(
        retriever=retriever,
        embedding_model=embedding_model,
        llm_model=llm_model,
        num_episodes=num_episodes,
        max_steps_per_episode=20,
        save_interval=100,
        eval_interval=50,
        log_interval=25,
        enable_profiling=True
    )
    
    # STEP 2: Run training
    print("\nSTEP 2: Running main training loop...")
    try:
        trained_agents = trainer.main_training_loop(experiment_name=experiment_name, use_wandb=False)
    except Exception as e:
        print(f"❌ Training failed: {e}")
        traceback.print_exc()
        raise
    
    # STEP 3: Final testing
    print("\nSTEP 3: Final comprehensive testing...")
    final_test_results = trainer.evaluate_agents(trained_agents, num_eval_episodes=50)
    
    print("\n🎉 TRAINING PIPELINE COMPLETE!")
    print("=" * 60)
    print(f"Final Performance Summary:")
    print(f"  Success Rate: {final_test_results['success_rate']:.2%}")
    print(f"  Average Final Price: ${final_test_results['avg_final_price']:.0f}")
    print(f"  Average Negotiation Length: {final_test_results['avg_turns']:.1f} turns")
    print(f"  Buyer Performance: {final_test_results['avg_buyer_reward']:.2f}")
    print(f"  Seller Performance: {final_test_results['avg_seller_reward']:.2f}")
    
    return trained_agents, trainer

def run_quick_test(retriever=None, embedding_model=None, llm_model=None):
    """
    Quick test function to verify everything works before full training.
    """
    print("🧪 Running quick system test...")
    
    try:
        # Test environment creation
        env = negotiation_env()
        env.reset()
        print("✅ Environment creation successful")
        
        # Test agent creation
        test_agent = ConversationalRAGAgent(
            agent_role="buyer",
            state_dim=64,  # Fixed to match environment
            action_dim=8,
            retriever=retriever,
            embedding_model=embedding_model,
            llm_model=llm_model,
            enable_profiling=False
        )
        print("✅ Agent creation successful")
        
        # Test observation
        obs = env.observe("buyer")
        print(f"✅ Observation shape: {obs.shape}")
        
        # Test action
        action_mask = env.action_mask("buyer")
        action, _, _ = test_agent.select_action(obs, action_mask, training=False)
        print(f"✅ Action selection successful: {action}")
        
        # Test environment step
        env.step(action)
        print("✅ Environment step successful")
        
        print("🎉 Quick test passed! System ready for training.")
        return True
        
    except Exception as e:
        print(f"❌ Quick test failed: {e}")
        traceback.print_exc()
        return False