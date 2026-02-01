from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import asyncio

from ..agents import OrchestratorAgent
from ..data.models import LearnerProfile, LearningStyle, DifficultyLevel

# Initialize FastAPI app
app = FastAPI(
    title="E-Learning Multi-Agent API",
    description="API for personalized learning recommendations with explainable AI",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize orchestrator (singleton)
orchestrator: Optional[OrchestratorAgent] = None


def get_orchestrator() -> OrchestratorAgent:
    """Get or create orchestrator instance."""
    global orchestrator
    if orchestrator is None:
        orchestrator = OrchestratorAgent()
    return orchestrator


# ============================================================================
# Request/Response Models
# ============================================================================

class LearnerProfileRequest(BaseModel):
    """Request model for learner profile."""
    learner_id: str
    learning_style: str = "mixed"  # visual, auditory, reading_writing, kinesthetic, mixed
    current_level: str = "intermediate"  # beginner, intermediate, advanced
    engagement_score: float = 0.5
    completed_courses: List[str] = []
    quiz_scores: Dict[str, float] = {}


class RecommendationRequest(BaseModel):
    """Request for recommendations."""
    profile: LearnerProfileRequest
    num_recommendations: int = 3


class PathPlanRequest(BaseModel):
    """Request for learning path."""
    profile: LearnerProfileRequest
    goal: str


class ContentRequest(BaseModel):
    """Request for content generation."""
    profile: LearnerProfileRequest
    topic: str
    include_quiz: bool = True


class ChatRequest(BaseModel):
    """Request for chat interface."""
    profile: LearnerProfileRequest
    message: str


class ExplanationRequest(BaseModel):
    """Request for explanation."""
    profile: LearnerProfileRequest
    course_id: str
    score: float = 0.5


# ============================================================================
# Helper Functions
# ============================================================================

def parse_profile(req: LearnerProfileRequest) -> LearnerProfile:
    """Convert request to LearnerProfile."""
    # Map string to enum
    style_map = {
        "visual": LearningStyle.VISUAL,
        "auditory": LearningStyle.AUDITORY,
        "reading_writing": LearningStyle.READING_WRITING,
        "kinesthetic": LearningStyle.KINESTHETIC,
        "mixed": LearningStyle.MIXED,
    }

    level_map = {
        "beginner": DifficultyLevel.BEGINNER,
        "intermediate": DifficultyLevel.INTERMEDIATE,
        "advanced": DifficultyLevel.ADVANCED,
    }

    return LearnerProfile(
        learner_id=req.learner_id,
        learning_style=style_map.get(req.learning_style, LearningStyle.MIXED),
        current_level=level_map.get(req.current_level, DifficultyLevel.INTERMEDIATE),
        engagement_score=req.engagement_score,
        completed_courses=req.completed_courses,
        quiz_scores=req.quiz_scores,
    )


# ============================================================================
# API Endpoints
# ============================================================================

@app.get("/")
async def root():
    """API root endpoint."""
    return {
        "name": "E-Learning Multi-Agent API",
        "version": "1.0.0",
        "endpoints": {
            "recommendations": "/api/recommend",
            "learning_path": "/api/plan",
            "content": "/api/learn",
            "explanation": "/api/explain",
            "chat": "/api/chat",
            "full_pipeline": "/api/pipeline",
            "courses": "/api/courses",
        }
    }


@app.get("/api/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy"}


@app.get("/api/courses")
async def get_courses():
    """Get all available courses."""
    orch = get_orchestrator()
    courses = []

    for course_id, course in orch.graph.courses.items():
        courses.append({
            "course_id": course.course_id,
            "title": course.title,
            "difficulty": course.difficulty,
            "topics": course.topics,
            "prerequisites": course.prerequisites,
            "duration_hours": course.duration_hours
        })

    return {"courses": courses, "total": len(courses)}


@app.post("/api/recommend")
async def get_recommendations(request: RecommendationRequest):
    """Get personalized course recommendations."""
    try:
        orch = get_orchestrator()
        profile = parse_profile(request.profile)

        result = await orch.process({
            "action": "recommend",
            "profile": profile,
            "completed": set(request.profile.completed_courses),
            "num_recommendations": request.num_recommendations
        })

        return result

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/plan")
async def create_learning_plan(request: PathPlanRequest):
    """Create a learning path to a goal."""
    try:
        orch = get_orchestrator()
        profile = parse_profile(request.profile)

        result = await orch.process({
            "action": "plan",
            "profile": profile,
            "goal": request.goal,
            "completed": set(request.profile.completed_courses)
        })

        return result

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/learn")
async def generate_learning_session(request: ContentRequest):
    """Generate a learning session with content and quiz."""
    try:
        orch = get_orchestrator()
        profile = parse_profile(request.profile)

        result = await orch.process({
            "action": "learn",
            "profile": profile,
            "topic": request.topic,
            "include_quiz": request.include_quiz
        })

        return result

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/explain")
async def explain_recommendation(request: ExplanationRequest):
    """Get detailed explanation for a course recommendation."""
    try:
        orch = get_orchestrator()
        profile = parse_profile(request.profile)

        result = await orch.xai_agent.process({
            "action": "full",
            "profile": profile,
            "course_id": request.course_id,
            "score": request.score
        })

        return result

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/chat")
async def chat(request: ChatRequest):
    """Natural language chat interface."""
    try:
        orch = get_orchestrator()
        profile = parse_profile(request.profile)

        result = await orch.chat(
            profile=profile,
            message=request.message,
            completed=set(request.profile.completed_courses)
        )

        return result

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/pipeline")
async def run_full_pipeline(request: PathPlanRequest):
    """Run the complete recommendation pipeline."""
    try:
        orch = get_orchestrator()
        profile = parse_profile(request.profile)

        result = await orch.process({
            "action": "full_pipeline",
            "profile": profile,
            "completed": set(request.profile.completed_courses),
            "goal": request.goal
        })

        return result

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# Run with: uvicorn src.api.main:app --reload
# ============================================================================
