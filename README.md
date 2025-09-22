Enhanced RAG Negotiation Agent
This project implements a reinforcement learning (RL) agent for a two-player negotiation task. The agent, built on a Proximal Policy Optimization (PPO) network, is enhanced with a Retrieval-Augmented Generation (RAG) system to improve its negotiation strategy by leveraging past negotiation examples.

Features
PPO-based RL Agent: The agent uses a PPO actor-critic network to learn optimal negotiation policies. The action space is discrete, encompassing actions like init_price, accept, reject, and various counter-offer types.

Conversational RAG System: The agent's observation space is enhanced with strategic advice and insights retrieved from a vector database of past negotiations.

Customizable Environment: The negotiation environment is built with the pettingzoo library and allows for custom parameters such as maximum turns, buyer budget, and seller reserve price.

Performance Profiling: A built-in profiler helps identify performance bottlenecks between LLM API calls and GPU training.

Experiment Tracking: The training loop includes optional integration with wandb for experiment tracking.

Dataset Integration: The Jupyter notebook demonstrates how to preprocess a custom CSV dataset, create a Chroma vector store, and use it as the knowledge base for the RAG system.

Project Structure
enhanced_rag_agent.py: Contains the core ConversationalRAGAgent class, which combines the PPO and RAG components. It also includes the PerformanceProfiler class for measuring training and API latency.

negotiation_env.py: Defines the custom two-player negotiation environment (raw_env).

training_phase.py: Implements the main training loop using the NegotiationTrainer class. It orchestrates the interaction between the agents and the environment, handles policy updates, and saves model checkpoints.

training_phase.ipynb: A Jupyter notebook that serves as the entry point for the project. It shows how to load data, prepare the RAG system, and initiate the training pipeline.

requirements.txt: Lists all necessary Python dependencies for the project.

Installation
To set up the environment and run the project, follow these steps.

Clone the repository or download the files.

Install the required libraries using pip:

Bash

pip install -r requirements.txt
Usage
The primary workflow is demonstrated in training_phase.ipynb. This notebook guides you through the following steps:

Environment Setup: Verify your GPU is available and a local or cloud-based environment is active.

Data Preprocessing: Load a negotiation dataset from a CSV file (e.g., craigslist_bargains.csv). The code then converts the dialogues into LangChain Document objects and creates a vector store for efficient retrieval.

Model Initialization: Instantiate the HuggingFaceEmbeddings model and a ChatGroq LLM, which are passed to the NegotiationTrainer.

Training: Run the run_complete_training_pipeline function to start training the buyer and seller agents over a specified number of episodes. The function will save the final models and training history upon completion.

A quick test function is also available in training_phase.py to ensure all components are working correctly before starting a full training run.
