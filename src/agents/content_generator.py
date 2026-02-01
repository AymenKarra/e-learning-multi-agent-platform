from typing import Any, Dict, List, Optional
from dotenv import load_dotenv
from openai import OpenAI

from .base import BaseAgent, AgentType
from ..data.models import (
    LearnerProfile, GeneratedContent, ContentType, DifficultyLevel
)
from ..rag.retriever import SimpleRetriever

load_dotenv()


class ContentGeneratorAgent(BaseAgent):
    """
    Agent that generates educational content using LLM + RAG.

    Uses retrieval-augmented generation to create relevant,
    personalized learning materials.
    """

    def __init__(
        self,
        retriever: Optional[SimpleRetriever] = None,
        openai_client: Optional[OpenAI] = None
    ):
        super().__init__(AgentType.CONTENT_GENERATOR)
        self.retriever = retriever or SimpleRetriever()
        self.client = openai_client or OpenAI()

    def get_capabilities(self) -> List[str]:
        return [
            "Generate learning articles",
            "Create quizzes and exercises",
            "Summarize content",
            "Adapt content to difficulty levels",
            "Personalize content for learning styles",
        ]

    async def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process a content generation request.

        Input can contain:
        - "action": "generate" or "quiz" (default: "generate")
        - "topic": Topic to generate content about
        - "difficulty": Target difficulty level
        - "profile": Optional learner profile for personalization
        """
        action = input_data.get("action", "generate")

        if action == "generate":
            return await self.generate_content(
                topic=input_data["topic"],
                difficulty=input_data.get("difficulty", "intermediate"),
                profile=input_data.get("profile"),
                content_type=input_data.get("content_type", "article")
            )

        elif action == "quiz":
            return await self.generate_quiz(
                topic=input_data["topic"],
                difficulty=input_data.get("difficulty", "intermediate"),
                num_questions=input_data.get("num_questions", 5)
            )

        else:
            return {"error": f"Unknown action: {action}"}

    async def generate_content(
        self,
        topic: str,
        difficulty: str = "intermediate",
        profile: Optional[LearnerProfile] = None,
        content_type: str = "article"
    ) -> Dict[str, Any]:
        """
        Generate educational content on a topic.

        Uses RAG to retrieve relevant context, then generates
        personalized content with LLM.
        """
        # Retrieve relevant context
        context_docs = self.retriever.retrieve(
            query=topic,
            top_k=3,
            filter_metadata={"difficulty": difficulty} if difficulty else None
        )

        context_text = "\n\n".join([doc["text"] for doc in context_docs])

        # Build personalization instructions
        personalization = ""
        if profile:
            personalization = f"""
Adapt the content for a learner with:
- Learning style: {profile.learning_style.value}
- Current level: {profile.current_level.value}
- Engagement: {"high" if profile.engagement_score > 0.7 else "moderate" if profile.engagement_score > 0.3 else "needs encouragement"}
"""

        # Generate content with LLM
        prompt = f"""Generate educational content about: {topic}

Difficulty level: {difficulty}
Content type: {content_type}
{personalization}

Use this context as reference (but expand beyond it):
{context_text}

Requirements:
- Clear explanations suitable for {difficulty} level
- Include practical examples
- Use engaging language
- Structure with sections if appropriate
"""

        response = self.client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are an expert educational content creator. Create clear, engaging learning materials."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=1000,
            temperature=0.7
        )

        generated_text = response.choices[0].message.content.strip()

        # Store in memory
        self.update_memory("last_generated", {
            "topic": topic,
            "content": generated_text
        })

        return {
            "topic": topic,
            "difficulty": difficulty,
            "content_type": content_type,
            "content": generated_text,
            "sources": [doc["id"] for doc in context_docs],
            "personalized": profile is not None
        }

    async def generate_quiz(
        self,
        topic: str,
        difficulty: str = "intermediate",
        num_questions: int = 5
    ) -> Dict[str, Any]:
        """
        Generate a quiz on a topic.

        Returns multiple-choice questions with answers.
        """
        # Retrieve context
        context_docs = self.retriever.retrieve(query=topic, top_k=3)
        context_text = "\n\n".join([doc["text"] for doc in context_docs])

        prompt = f"""Create a quiz about: {topic}

Difficulty: {difficulty}
Number of questions: {num_questions}

Context for reference:
{context_text}

Generate {num_questions} multiple-choice questions. For each question provide:
1. The question
2. Four options (A, B, C, D)
3. The correct answer
4. A brief explanation

Format as JSON array:
[
  {{
    "question": "...",
    "options": {{"A": "...", "B": "...", "C": "...", "D": "..."}},
    "correct": "A",
    "explanation": "..."
  }}
]
"""

        response = self.client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are an expert quiz creator. Create clear, educational assessments. Return valid JSON only."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=1500,
            temperature=0.7
        )

        # Parse JSON response
        import json
        try:
            # Extract JSON from response
            response_text = response.choices[0].message.content.strip()
            # Handle markdown code blocks
            if "```json" in response_text:
                response_text = response_text.split("```json")[1].split("```")[0]
            elif "```" in response_text:
                response_text = response_text.split("```")[1].split("```")[0]

            questions = json.loads(response_text)
        except json.JSONDecodeError:
            questions = [{"error": "Failed to parse quiz", "raw": response_text}]

        return {
            "topic": topic,
            "difficulty": difficulty,
            "num_questions": num_questions,
            "questions": questions,
            "sources": [doc["id"] for doc in context_docs]
        }

