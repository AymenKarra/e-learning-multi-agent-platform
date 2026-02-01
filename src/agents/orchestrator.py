from typing import Any, Dict, List, Optional, Set, TypedDict
from dotenv import load_dotenv
from openai import OpenAI

from langgraph.graph import StateGraph, END, START

from .base import BaseAgent, AgentType
from .profiling import ProfilingAgent
from .content_generator import ContentGeneratorAgent
from .path_planning import PathPlanningAgent
from .recommendation import RecommendationAgent
from .xai import XAIAgent
from ..data.models import LearnerProfile, StudentData
from ..data.course_graph import CourseGraph, load_course_graph
from ..rag.retriever import SimpleRetriever, init_sample_content

load_dotenv()


# =============================================================================
# LangGraph State Definition
# =============================================================================

class WorkflowState(TypedDict, total=False):
    """
    State that flows through the LangGraph workflow.

    Each node reads from and writes to this shared state.
    """
    # Input - can be either StudentData or LearnerProfile
    learner_id: str
    student_data: Optional[StudentData]  # Raw data for profiling
    profile: Optional[LearnerProfile]  # Processed profile
    completed_courses: Set[str]
    goal: Optional[str]
    topic: Optional[str]
    action: str
    num_recommendations: int
    include_quiz: bool
    user_ratings: List[Dict[str, Any]]  # User course ratings for CF

    # Results from each agent
    profiling_explanation: Dict[str, Any]
    recommendations: List[Dict[str, Any]]
    learning_path: Dict[str, Any]
    explanation: Dict[str, Any]
    content: Dict[str, Any]
    quiz: Dict[str, Any]

    # Workflow tracking
    workflow_steps: List[str]
    error: Optional[str]


# =============================================================================
# Orchestrator Agent with LangGraph
# =============================================================================

class OrchestratorAgent(BaseAgent):
    """
    Central orchestrator that coordinates all agents using LangGraph.

    Uses a StateGraph to define the workflow:
    - Nodes: Individual agent processing steps
    - Edges: Transitions between agents
    - State: Shared data flowing through the workflow
    """

    def __init__(
        self,
        course_graph: Optional[CourseGraph] = None,
        retriever: Optional[SimpleRetriever] = None,
        openai_client: Optional[OpenAI] = None
    ):
        super().__init__(AgentType.ORCHESTRATOR)

        # Shared resources
        self.graph = course_graph or load_course_graph()
        self.retriever = retriever or SimpleRetriever()
        self.client = openai_client or OpenAI()

        # Initialize sample content if needed
        if self.retriever.get_count() == 0:
            init_sample_content(self.retriever)

        # Initialize all agents with shared resources
        self.profiling_agent = ProfilingAgent(openai_client=self.client)
        self.content_agent = ContentGeneratorAgent(
            retriever=self.retriever,
            openai_client=self.client
        )
        self.path_agent = PathPlanningAgent(course_graph=self.graph)
        self.recommendation_agent = RecommendationAgent(
            course_graph=self.graph,
            openai_client=self.client
        )
        self.xai_agent = XAIAgent(
            course_graph=self.graph,
            openai_client=self.client
        )

        # Build the LangGraph workflows
        self._build_workflows()

    def _build_workflows(self):
        """Build all LangGraph workflows."""
        self.profiling_graph = self._build_profiling_workflow()
        self.recommendation_graph = self._build_recommendation_workflow()
        self.learning_session_graph = self._build_learning_session_workflow()
        self.learning_plan_graph = self._build_learning_plan_workflow()

    # =========================================================================
    # Profiling Workflow
    # =========================================================================

    def _build_profiling_workflow(self) -> StateGraph:
        """
        Build the profiling workflow.

        Flow:
            START -> profile_from_data -> explain_profiling -> END
        """
        workflow = StateGraph(WorkflowState)

        # Add nodes
        workflow.add_node("profile_from_data", self._node_profile_from_data)
        workflow.add_node("explain_profiling", self._node_explain_profiling)

        # Linear flow: START -> profile -> explain -> END
        workflow.add_edge(START, "profile_from_data")
        workflow.add_edge("profile_from_data", "explain_profiling")
        workflow.add_edge("explain_profiling", END)

        return workflow.compile()

    async def _node_profile_from_data(self, state: WorkflowState) -> Dict[str, Any]:
        """Node: Convert StudentData to LearnerProfile using profiling agent."""
        student_data = state.get("student_data")

        if not student_data:
            return {"error": "No student_data provided for profiling"}

        # Use profiling agent to convert StudentData to LearnerProfile
        profile = await self.profiling_agent.process({
            "action": "analyze",
            "student_data": student_data
        })

        steps = state.get("workflow_steps", [])
        steps.append("profile_from_data")

        return {
            "profile": profile,
            "workflow_steps": steps
        }

    async def _node_explain_profiling(self, state: WorkflowState) -> Dict[str, Any]:
        """Node: Generate explanation for profiling/cluster assignment."""
        profile = state.get("profile")
        student_data = state.get("student_data")

        if not profile or not student_data:
            return {"error": "No profile or student_data available for explanation"}

        # Generate profiling explanation using XAI agent
        if profile.cluster_id is not None:
            explanation = await self.xai_agent.process({
                "action": "explain_profiling",
                "student_data": student_data,
                "cluster_id": profile.cluster_id,
                "cluster_name": profile.cluster_name or ""
            })
        else:
            explanation = {"summary": "Profile created without cluster assignment."}

        steps = state.get("workflow_steps", [])
        steps.append("explain_profiling")

        return {
            "profiling_explanation": explanation,
            "workflow_steps": steps
        }

    # =========================================================================
    # Recommendation Workflow
    # =========================================================================

    def _build_recommendation_workflow(self) -> StateGraph:
        """
        Build workflow for getting recommendations with explanations.

        Flow: START -> recommendation -> explain_recommendations -> END

        Note: Requires LearnerProfile as input (use profiling_workflow first if needed).
        """
        workflow = StateGraph(WorkflowState)

        workflow.add_node("recommendation", self._node_recommendation)
        workflow.add_node("explain_recommendations", self._node_explain_recommendations)

        # Linear flow: START -> recommendation -> explain -> END
        workflow.add_edge(START, "recommendation")
        workflow.add_edge("recommendation", "explain_recommendations")
        workflow.add_edge("explain_recommendations", END)

        return workflow.compile()
    
    async def _node_recommendation(self, state: WorkflowState) -> Dict[str, Any]:
        """Node: Get course recommendations."""
        profile = state.get("profile")

        if not profile:
            return {"error": "No profile available for recommendations"}

        completed = state.get("completed_courses", set())
        num_recs = state.get("num_recommendations", 3)
        user_ratings = state.get("user_ratings", [])

        result = await self.recommendation_agent.process({
            "action": "recommend",
            "profile": profile,
            "completed": completed,
            "num_recommendations": num_recs,
            "user_ratings": user_ratings
        })

        steps = state.get("workflow_steps", [])
        steps.append("recommendation")

        return {
            "recommendations": result,
            "workflow_steps": steps
        }
    
    async def _node_explain_recommendations(self, state: WorkflowState) -> Dict[str, Any]:
        """Node: Add detailed explanations to recommendations."""
        profile = state.get("profile")

        if not profile:
            return {"error": "No profile available for explanations"}

        recs_list = state.get("recommendations", [])

        # Use new explain_recommendation action for all recommendations at once
        explanation_result = await self.xai_agent.process({
            "action": "explain_recommendation",
            "profile": profile,
            "recommendations": recs_list
        })

        # explanations: list of {course_id, explanation}
        explanations = explanation_result.get("explanations", [])
        by_course = {e["course_id"]: e["explanation"] for e in explanations if isinstance(e, dict)}

        # Add explanation to each recommendation
        recs_with_explanation = []
        for r in recs_list:
            rec = dict(r)
            rec["explanation"] = by_course.get(rec.get("course_id", ""), "")
            recs_with_explanation.append(rec)

        return {"recommendations": recs_with_explanation}

    # =========================================================================
    # Learning Session Workflow
    # =========================================================================

    def _build_learning_session_workflow(self) -> StateGraph:
        """
        Build workflow for generating a learning session.

        Flow: START -> generate_content -> [generate_quiz] -> END

        Note: Requires LearnerProfile as input (use profiling_workflow first if needed).
        """
        workflow = StateGraph(WorkflowState)

        workflow.add_node("generate_content", self._node_generate_content)
        workflow.add_node("generate_quiz", self._node_generate_quiz)

        # Linear flow: START -> generate_content
        workflow.add_edge(START, "generate_content")

        # Conditional: generate quiz if requested
        workflow.add_conditional_edges(
            "generate_content",
            self._should_generate_quiz,
            {
                "with_quiz": "generate_quiz",
                "no_quiz": END
            }
        )

        workflow.add_edge("generate_quiz", END)

        return workflow.compile()

    def _should_generate_quiz(self, state: WorkflowState) -> str:
        """Conditional edge: determine if quiz should be generated."""
        if state.get("include_quiz", True):
            return "with_quiz"
        return "no_quiz"

    async def _node_generate_content(self, state: WorkflowState) -> Dict[str, Any]:
        """Node: Generate learning content for a topic."""
        profile = state.get("profile")
        
        if not profile:
            return {"error": "No profile available for content generation"}
        
        topic = state.get("topic", "")

        result = await self.content_agent.process({
            "action": "generate",
            "topic": topic,
            "difficulty": profile.current_level.value,
            "profile": profile
        })

        return {"content": result}

    async def _node_generate_quiz(self, state: WorkflowState) -> Dict[str, Any]:
        """Node: Generate quiz for the topic."""
        profile = state.get("profile")
        
        if not profile:
            return {"error": "No profile available for quiz generation"}
        
        topic = state.get("topic", "")

        result = await self.content_agent.process({
            "action": "quiz",
            "topic": topic,
            "difficulty": profile.current_level.value,
            "num_questions": 3
        })

        return {"quiz": result}

    # =========================================================================
    # Learning Plan Workflow
    # =========================================================================

    def _build_learning_plan_workflow(self) -> StateGraph:
        """
        Build workflow for creating a comprehensive learning plan.

        Flow: START -> path_planning -> explain_path -> END

        Note: Requires LearnerProfile as input (use profiling_workflow first if needed).
        """
        workflow = StateGraph(WorkflowState)

        workflow.add_node("path_planning", self._node_path_planning)
        workflow.add_node("explain_path", self._node_explain_path)

        # Linear flow: START -> path_planning -> explain -> END
        workflow.add_edge(START, "path_planning")
        workflow.add_edge("path_planning", "explain_path")
        workflow.add_edge("explain_path", END)

        return workflow.compile()


    async def _node_path_planning(self, state: WorkflowState) -> Dict[str, Any]:
        """Node: Plan learning path to goal."""
        profile = state.get("profile")
        
        if not profile:
            return {"learning_path": {"error": "No profile available for path planning"}}
        
        goal = state.get("goal")
        completed = state.get("completed_courses", set())

        if not goal:
            return {"learning_path": {"error": "No goal specified"}}

        result = await self.path_agent.process({
            "action": "plan",
            "goal": goal,
            "profile": profile,
            "completed": completed
        })

        steps = state.get("workflow_steps", [])
        steps.append("path_planning")

        return {
            "learning_path": result,
            "workflow_steps": steps
        }

    async def _node_explain_path(self, state: WorkflowState) -> Dict[str, Any]:
        """Node: Add explanations to learning path."""
        profile = state.get("profile")

        if not profile:
            return {"error": "No profile available for path explanation"}

        learning_path = state.get("learning_path", {})

        if "error" in learning_path:
            return {}

        path_courses = learning_path.get("path", [])
        completed = list(state.get("completed_courses", set()))

        # Use new explain_path action for prerequisite reasoning
        path_explanation = await self.xai_agent.process({
            "action": "explain_path",
            "learning_path": path_courses,
            "completed_courses": completed,
            "profile": profile
        })

        return {
            "learning_path": {
                **learning_path,
                "path": path_courses,
                "path_explanation": path_explanation.get("summary"),
                "reasoning_steps": path_explanation.get("reasoning_steps", []),
                "adaptations": path_explanation.get("adaptations", [])
            }
        }




    # =========================================================================
    # Public API Methods
    # =========================================================================

    def get_capabilities(self) -> List[str]:
        return [
            "Coordinate all agents using LangGraph",
            "Execute complete workflows with state management",
            "Provide personalized learning experience",
            "Generate explained recommendations",
            "Create learning paths with content",
        ]

    async def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process an orchestration request.

        Input can contain:
        - "action": "profile", "recommend", "learn", "plan"
        - "profile": LearnerProfile (required for recommend, learn, plan)
        - "student_data": StudentData (required for profile action)
        - "goal": Learning goal (for path planning)
        - "topic": Topic for content generation
        """
        action = input_data.get("action", "recommend")

        # Determine if we have StudentData or LearnerProfile
        student_data = input_data.get("student_data")
        profile = input_data.get("profile")

        if action == "profile":
            return await self.run_profiling(
                student_data=student_data
            )

        elif action == "recommend":
            return await self.get_recommendations_with_explanations(
                profile=profile,
                completed=set(input_data.get("completed", [])),
                num_recommendations=input_data.get("num_recommendations", 3),
                user_ratings=input_data.get("user_ratings", [])
            )

        elif action == "learn":
            return await self.generate_learning_session(
                profile=profile,
                topic=input_data["topic"],
                include_quiz=input_data.get("include_quiz", True)
            )

        elif action == "plan":
            return await self.create_learning_plan(
                profile=profile,
                goal=input_data["goal"],
                completed=set(input_data.get("completed", []))
            )

        else:
            return {"error": f"Unknown action: {action}"}

    async def run_profiling(
        self,
        student_data: Optional[StudentData] = None
    ) -> Dict[str, Any]:
        """
        Run the profiling pipeline using LangGraph.

        Workflow:
        1. Profile from student data (cluster assignment)
        2. Generate profiling explanation (SHAP-based)

        Args:
            student_data: Raw student interaction data

        Returns:
            Dict with profile and explanation
        """
        if not student_data:
            return {"error": "student_data must be provided for profiling"}

        # Prepare initial state
        initial_state: WorkflowState = {
            "learner_id": student_data.learner_id,
            "student_data": student_data,
            "workflow_steps": []
        }

        # Execute the LangGraph profiling workflow
        final_state = await self.profiling_graph.ainvoke(initial_state)

        # Build result from final state
        profile = final_state.get("profile")
        profiling_explanation = final_state.get("profiling_explanation", {})

        return {
            "learner_id": student_data.learner_id,
            "workflow_steps": final_state.get("workflow_steps", []),
            "profile": profile,
            "profiling_explanation": profiling_explanation
        }

    async def get_recommendations_with_explanations(
        self,
        profile: Optional[LearnerProfile] = None,
        completed: Optional[Set[str]] = None,
        num_recommendations: int = 3,
        user_ratings: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """
        Get recommendations with full XAI explanations using LangGraph.

        Note: Requires LearnerProfile. Use run_profiling() first if you have StudentData.
        """
        if not profile:
            return {"error": "LearnerProfile must be provided. Use run_profiling() first if you have StudentData."}

        completed = completed or set()
        learner_id = profile.learner_id

        initial_state: WorkflowState = {
            "learner_id": learner_id,
            "profile": profile,
            "completed_courses": completed,
            "num_recommendations": num_recommendations,
            "user_ratings": user_ratings or [],
            "workflow_steps": []
        }

        final_state = await self.recommendation_graph.ainvoke(initial_state)

        recs_list = final_state.get("recommendations", [])
        return {
            "learner_id": learner_id,
            "recommendations": recs_list,
            "method": "hybrid"
        }

    async def generate_learning_session(
        self,
        profile: Optional[LearnerProfile] = None,
        topic: str = "",
        include_quiz: bool = True
    ) -> Dict[str, Any]:
        """
        Generate a complete learning session using LangGraph.

        Note: Requires LearnerProfile. Use run_profiling() first if you have StudentData.
        """
        if not profile:
            return {"error": "LearnerProfile must be provided. Use run_profiling() first if you have StudentData."}

        learner_id = profile.learner_id
        completed = set(profile.completed_courses)

        initial_state: WorkflowState = {
            "learner_id": learner_id,
            "profile": profile,
            "completed_courses": completed,
            "topic": topic,
            "include_quiz": include_quiz,
            "workflow_steps": []
        }

        final_state = await self.learning_session_graph.ainvoke(initial_state)

        result = {
            "learner_id": learner_id,
            "topic": topic,
            "content": final_state.get("content")
        }

        if include_quiz:
            result["quiz"] = final_state.get("quiz")

        return result

    async def create_learning_plan(
        self,
        profile: Optional[LearnerProfile] = None,
        goal: str = "",
        completed: Optional[Set[str]] = None
    ) -> Dict[str, Any]:
        """
        Create a comprehensive learning plan using LangGraph.

        Note: Requires LearnerProfile. Use run_profiling() first if you have StudentData.
        """
        if not profile:
            return {"error": "LearnerProfile must be provided. Use run_profiling() first if you have StudentData."}

        learner_id = profile.learner_id
        completed = completed or set(profile.completed_courses)

        initial_state: WorkflowState = {
            "learner_id": learner_id,
            "profile": profile,
            "completed_courses": completed,
            "goal": goal,
            "workflow_steps": []
        }

        final_state = await self.learning_plan_graph.ainvoke(initial_state)

        learning_path = final_state.get("learning_path", {})

        if "error" in learning_path:
            return learning_path

        return {
            "learner_id": learner_id,
            "goal": learning_path.get("goal_title"),
            "total_courses": learning_path.get("total_courses"),
            "total_hours": learning_path.get("total_hours"),
            "path": learning_path.get("path", []),
            "path_explanation": learning_path.get("path_explanation"),
            "reasoning_steps": learning_path.get("reasoning_steps", []),
            "adaptations": learning_path.get("adaptations", []),
        }

    async def chat(
        self,
        profile: Optional[LearnerProfile] = None,
        message: str = "",
        completed: Optional[Set[str]] = None
    ) -> Dict[str, Any]:
        """
        Natural language interface to the system.

        Interprets user intent and routes to appropriate workflow.

        Note: Requires LearnerProfile. Use run_profiling() first if you have StudentData.
        """
        if not profile:
            return {"error": "LearnerProfile must be provided. Use run_profiling() first if you have StudentData."}

        learner_id = profile.learner_id
        completed = completed or set(profile.completed_courses)

        # Use LLM to determine intent
        prompt = f"""Analyze this learner message and determine the intent.

Message: "{message}"

Possible intents:
1. recommend - wants course recommendations
2. learn - wants to learn about a topic
3. plan - wants a learning path to a goal
4. explain - wants explanation of a recommendation
5. quiz - wants a quiz on a topic

Return JSON with:
- intent: one of the above
- topic: extracted topic/goal if any
- details: any other relevant info

Return ONLY valid JSON."""

        try:
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "You are an intent classifier. Return only valid JSON."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=100,
                temperature=0.3
            )

            import json
            response_text = response.choices[0].message.content.strip()
            if "```" in response_text:
                response_text = response_text.split("```")[1].split("```")[0]
                if response_text.startswith("json"):
                    response_text = response_text[4:]

            intent_data = json.loads(response_text)
            intent = intent_data.get("intent", "recommend")
            topic = intent_data.get("topic")

        except Exception:
            intent = "recommend"
            topic = None

        # Route to appropriate LangGraph workflow
        if intent == "recommend":
            return await self.get_recommendations_with_explanations(
                profile=profile,
                completed=completed
            )
        elif intent == "learn" and topic:
            return await self.generate_learning_session(
                profile=profile,
                topic=topic
            )
        elif intent == "plan" and topic:
            return await self.create_learning_plan(
                profile=profile,
                goal=topic,
                completed=completed
            )
        elif intent == "quiz" and topic:
            return await self.content_agent.process({
                "action": "quiz",
                "topic": topic,
                "difficulty": profile.current_level.value
            })
        else:
            return await self.get_recommendations_with_explanations(
                profile=profile,
                completed=completed
            )


# =============================================================================
# Workflow Visualization Helper
# =============================================================================

def get_workflow_diagram() -> str:
    """
    Returns ASCII diagram of the LangGraph workflows.

    Useful for documentation and understanding the system.
    """
    return """
    PROFILING WORKFLOW (LangGraph)
    ==============================

                    ┌─────────────────┐
                    │      START      │
                    │  (StudentData)  │
                    └────────┬────────┘
                             │
                             ▼
                    ┌─────────────────┐
                    │ Profile Analysis │
                    │   (Profiling    │
                    │     Agent)      │
                    └────────┬────────┘
                             │
                             ▼
                    ┌─────────────────┐
                    │ Explain Profile │
                    │  (XAI Agent -   │
                    │   SHAP-based)   │
                    └────────┬────────┘
                             │
                             ▼
                    ┌─────────────────┐
                    │       END       │
                    │ (LearnerProfile │
                    │  + Explanation) │
                    └─────────────────┘


    RECOMMENDATION WORKFLOW
    =======================

        START (LearnerProfile) -> Recommendation -> Explain Recommendations -> END


    LEARNING SESSION WORKFLOW
    =========================

        START (LearnerProfile) -> Generate Content -> [Quiz?] -> Suggest Next -> END
                                                        │
                                                   Yes: Generate Quiz


    LEARNING PLAN WORKFLOW
    ======================

        START (LearnerProfile) -> Path Planning -> Explain Path -> END


    NOTE: All workflows except Profiling require a LearnerProfile as input.
          Use the Profiling workflow first if you have StudentData.
    """
