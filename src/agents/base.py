from abc import ABC, abstractmethod
from typing import Any, Dict, Optional
from pydantic import BaseModel
from enum import Enum


class AgentType(str, Enum):
    """Types of agents in the system."""
    PROFILING = "profiling"
    PATH_PLANNING = "path_planning"
    CONTENT_GENERATOR = "content_generator"
    RECOMMENDATION = "recommendation"
    XAI = "xai"
    ORCHESTRATOR = "orchestrator"


class AgentMessage(BaseModel):
    """Message passed between agents."""
    sender: AgentType
    receiver: Optional[AgentType] = None  # None means broadcast
    content: Dict[str, Any]
    message_type: str = "request"  # request, response, notification


class AgentState(BaseModel):
    """State maintained by an agent."""
    agent_type: AgentType
    is_active: bool = True
    memory: Dict[str, Any] = {}
    last_action: Optional[str] = None


class BaseAgent(ABC):
    """
    Abstract base class for all agents in the system.

    Each agent must implement:
    - process(): Main processing logic
    - get_capabilities(): Returns what the agent can do
    """

    def __init__(self, agent_type: AgentType):
        self.agent_type = agent_type
        self.state = AgentState(agent_type=agent_type)
        self._memory: Dict[str, Any] = {}

    @abstractmethod
    async def process(self, input_data: Dict[str, Any]) -> Any:
        """
        Process input and return output.

        Args:
            input_data: Input data for the agent to process

        Returns:
            Processed output (type depends on agent)
        """
        pass

    @abstractmethod
    def get_capabilities(self) -> list[str]:
        """
        Return list of capabilities this agent provides.

        Returns:
            List of capability descriptions
        """
        pass

    def update_memory(self, key: str, value: Any) -> None:
        """Store information in agent's memory."""
        self._memory[key] = value
        self.state.memory = self._memory


    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(type={self.agent_type.value})"
