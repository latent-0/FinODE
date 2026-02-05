# FINODE Advanced Guide

## Deep Dive: Agent Architecture

### 1. Agent Communication Protocol

All agents communicate via **typed messages** (never direct state access):

```python
from finode.agents.base_agent import AgentMessage

# Create a message
message = AgentMessage(
    sender_agent="SupervisorAgent",
    recipient_agent="ExecutorAgent",
    message_type="query",  # "query", "response", "error", "ack"
    content={
        "task_id": "task_1",
        "description": "Calculate compound interest",
        "parameters": {"principal": 1000, "rate": 0.07}
    }
)

# Process message
response = executor_agent.process_message(message)
```

### 2. Extending with Custom Agents

Create your own agent by inheriting from `BaseAgent`:

```python
from finode.agents.base_agent import BaseAgent, AgentMessage
import time

class CustomFinancialAgent(BaseAgent):
    """Custom agent for specialized financial analysis"""
    
    def __init__(self, groq_client):
        super().__init__("CustomFinancialAgent", groq_client)
    
    def process_message(self, message: AgentMessage) -> AgentMessage:
        """Process incoming message"""
        self.state.status = "processing"
        start_time = time.time()
        
        try:
            # Extract input
            data = message.content.get("data", {})
            
            # Your custom logic
            result = self.analyze_portfolio(data)
            
            # Update state
            self.state.status = "done"
            self.state.last_result = result
            self.state.execution_time_ms = (time.time() - start_time) * 1000
            self.log_message(message)
            
            # Return response
            return AgentMessage(
                sender_agent="CustomFinancialAgent",
                recipient_agent=message.sender_agent,
                message_type="response",
                content=result,
            )
        except Exception as e:
            self.state.status = "error"
            self.state.error_message = str(e)
            return AgentMessage(
                sender_agent="CustomFinancialAgent",
                recipient_agent=message.sender_agent,
                message_type="error",
                content={"error": str(e)},
            )
    
    def analyze_portfolio(self, data):
        """Your custom analysis logic"""
        return {"analysis": "custom result"}
```

### 3. Adding New Tools to ExecutorAgent

Register new financial tools:

```python
from finode.agents.executor import ExecutorAgent

# Create executor
executor = ExecutorAgent(groq_client)

# Add custom tool
def stock_price_calculator(symbol: str, current_price: float, target_return: float):
    """Calculate required growth for target return"""
    return current_price * (1 + target_return)

executor.available_tools["stock_target_price"] = stock_price_calculator
```

### 4. Fact Verification Customization

Adjust verification thresholds:

```python
from finode.agents.fact_guard import FactGuardAgent

# Create with custom threshold
fact_guard = FactGuardAgent(
    groq_client,
    similarity_threshold=0.75  # Stricter verification
)

# Or modify after creation
fact_guard.similarity_threshold = 0.80
```

### 5. Privacy Policies

Define custom access control:

```python
from finode.agents.privacy import PrivacyGovernorAgent

privacy_gov = PrivacyGovernorAgent(groq_client)

# Add custom policy
privacy_gov.access_policy["executive"] = [
    "aggregate",
    "trend", 
    "public",
    "anonymized",
    "detailed",
    "confidential"  # Custom level
]
```

## Performance Tuning

### 1. Parallel Execution (Future)

```python
# Extended SupervisorAgent for parallel task execution
class ParallelSupervisorAgent(SupervisorAgent):
    def execute_tasks_parallel(self, tasks, max_workers=4):
        """Execute independent tasks in parallel"""
        from concurrent.futures import ThreadPoolExecutor
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(self._execute_task_with_retry, task): task
                for task in tasks
            }
            
            results = {}
            for future in futures:
                task = futures[future]
                results[task['task_id']] = future.result()
            
            return results
```

### 2. Caching LLM Responses

```python
from functools import lru_cache

class CachedGroqClient:
    def __init__(self, groq_client, cache_size=1000):
        self.groq_client = groq_client
        self._cache_infer = lru_cache(maxsize=cache_size)(
            self._infer_cached
        )
    
    def infer(self, messages, system_prompt=None, **kwargs):
        # Convert to hashable format
        msg_tuple = tuple((m.role, m.content) for m in messages)
        return self._cache_infer(msg_tuple, system_prompt, **tuple(kwargs.items()))
    
    def _infer_cached(self, messages_tuple, system_prompt, kwargs_tuple):
        # Reconstruct messages
        from finode.llm.groq_client import GroqMessage
        messages = [GroqMessage(role=r, content=c) for r, c in messages_tuple]
        kwargs = dict(kwargs_tuple)
        
        return self.groq_client.infer(messages, system_prompt, **kwargs)
```

### 3. Vector Database Integration

```python
# Replace in-memory document store with FAISS or Milvus

from faiss import IndexFlatL2
import numpy as np

class FAISSRetriever:
    def __init__(self, embedding_dim=384):
        self.index = IndexFlatL2(embedding_dim)
        self.documents = {}
    
    def add_documents(self, documents, embeddings):
        """Add documents to FAISS index"""
        vectors = np.array(embeddings).astype('float32')
        self.index.add(vectors)
        
        for i, doc in enumerate(documents):
            self.documents[i] = doc
    
    def search(self, query_embedding, k=5):
        """Search for similar documents"""
        query_vec = np.array([query_embedding]).astype('float32')
        distances, indices = self.index.search(query_vec, k)
        
        return [self.documents[i] for i in indices[0]]
```

## Temporal Reasoning Extension

### Neural ODE with PyTorch

```python
import torch
import torch.nn as nn
from torchdiffeq import odeint

class FinancialODE(nn.Module):
    """Neural ODE for financial time series"""
    
    def __init__(self, input_dim=1, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim)
        )
    
    def forward(self, t, y):
        """ODE dynamics: dy/dt = net(y)"""
        return self.net(y)

class AdvancedTemporalAgent(TemporalReasoningAgent):
    def __init__(self, groq_client):
        super().__init__(groq_client)
        self.ode_model = FinancialODE()
        self.optimizer = torch.optim.Adam(self.ode_model.parameters())
    
    def forecast_neural_ode(self, timeseries, forecast_horizon):
        """Forecast using Neural ODE"""
        times = torch.tensor([t for t, _ in timeseries], dtype=torch.float32)
        values = torch.tensor([v for _, v in timeseries], dtype=torch.float32)
        
        y0 = values[-1:].unsqueeze(0)
        
        t_eval = torch.linspace(times[-1], times[-1] + forecast_horizon, 100)
        forecast = odeint(self.ode_model, y0, t_eval)
        
        return forecast.detach().numpy()
```

## Monitoring & Logging

### Structured Logging

```python
import logging
import json
from datetime import datetime

class StructuredLogger:
    def __init__(self, log_file="finode_execution.jsonl"):
        self.log_file = log_file
    
    def log_event(self, event_type, agent, data):
        """Log structured event"""
        log_entry = {
            "timestamp": datetime.utcnow().isoformat(),
            "event_type": event_type,
            "agent": agent,
            "data": data,
        }
        
        with open(self.log_file, "a") as f:
            f.write(json.dumps(log_entry) + "\n")

# Usage
logger = StructuredLogger()
logger.log_event(
    "agent_execution",
    "RetrievalAgent",
    {
        "query": "Apple revenue",
        "documents_retrieved": 5,
        "execution_time_ms": 234.5
    }
)
```

## Testing

### Unit Testing Agents

```python
import pytest
from finode.agents.base_agent import AgentMessage

def test_executor_agent_calculation():
    """Test ExecutorAgent calculation accuracy"""
    from finode.agents.executor import ExecutorAgent
    
    executor = ExecutorAgent(groq_client=None)
    
    # Test compound interest
    result = executor._calc_compound_interest(
        principal=1000,
        rate=7.0,
        periods=10,
        compounds_per_year=1
    )
    
    expected = 1967.15
    assert abs(result - expected) < 1.0

def test_fact_guard_similarity():
    """Test fact verification similarity scoring"""
    from finode.agents.fact_guard import FactGuardAgent
    
    fact_guard = FactGuardAgent(groq_client=None)
    
    claim = "Apple revenue was $93.7 billion"
    doc_content = "Apple Q3 revenue: $93.7 billion in 2024"
    
    similarity = fact_guard.embedding_generator.cosine_similarity(
        fact_guard.embedding_generator.embed_text(claim),
        fact_guard.embedding_generator.embed_text(doc_content)
    )
    
    assert similarity > 0.8
```

## Deployment

### Docker Deployment

```dockerfile
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY finode/ ./finode
COPY finode/configs/settings.yaml ./finode/configs/

ENV GROQ_API_KEY=${GROQ_API_KEY}

CMD ["uvicorn", "finode.api.server:app", "--host", "0.0.0.0", "--port", "8000"]
```

Build and run:
```bash
docker build -t finode:latest .
docker run -e GROQ_API_KEY=$GROQ_API_KEY finode:latest
```

### Environment Variables

```bash
# Required
export GROQ_API_KEY="gsk_..."

# Optional
export FINODE_LOG_LEVEL="INFO"
export FINODE_CACHE_SIZE="1000"
export FINODE_MAX_RETRIES="3"
export FINODE_TIMEOUT_MS="30000"
```

## Metrics & Monitoring

Track system performance:

```python
from dataclasses import dataclass
from typing import List

@dataclass
class SystemMetrics:
    total_queries: int = 0
    successful_queries: int = 0
    avg_execution_time_ms: float = 0.0
    total_tokens_used: int = 0
    hallucination_rate: float = 0.0
    verification_success_rate: float = 0.0
    
    def to_dict(self):
        return {
            "total_queries": self.total_queries,
            "successful_queries": self.successful_queries,
            "success_rate": self.successful_queries / max(self.total_queries, 1),
            "avg_execution_time_ms": self.avg_execution_time_ms,
            "total_tokens": self.total_tokens_used,
            "hallucination_rate": self.hallucination_rate,
            "verification_success_rate": self.verification_success_rate,
        }

# Track metrics
metrics = SystemMetrics()
metrics.total_queries += 1
metrics.successful_queries += 1 if result["verified"] else 0
```

---

**Need more help?** Check `finode/demo/run_query.py` for complete examples.
