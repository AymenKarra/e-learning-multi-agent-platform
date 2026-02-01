import streamlit as st
import asyncio
import json
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.agents import OrchestratorAgent
from src.data.models import LearnerProfile, StudentData, LearningStyle, DifficultyLevel, EngagementLevel
from src.data.course_graph import load_course_graph


# ============================================================================
# Initialize
# ============================================================================

@st.cache_resource
def get_orchestrator():
    """Initialize orchestrator (cached)."""
    return OrchestratorAgent()


@st.cache_data
def load_courses_list():
    """Load courses from JSON file."""
    courses_path = Path(__file__).parent / "data" / "courses.json"
    if not courses_path.exists():
        raise FileNotFoundError(
            f"Courses file not found: {courses_path}. "
            "Ensure data/courses.json exists (e.g. from project data)."
        )
    with open(courses_path, 'r') as f:
        data = json.load(f)
    return [c["course_id"] for c in data.get("courses", [])]


def save_user_rating(learner_id: str, course_id: str, rating: int):
    """Save a user rating to user_ratings.json."""
    ratings_path = Path(__file__).parent / "data" / "user_ratings.json"

    # Load existing ratings
    if ratings_path.exists():
        with open(ratings_path, 'r') as f:
            data = json.load(f)
    else:
        data = {"description": "User-course ratings for collaborative filtering", "ratings": []}

    # Check if rating already exists for this user-course pair
    ratings = data.get("ratings", [])
    existing_idx = None
    for i, r in enumerate(ratings):
        if (r.get("student_id") == learner_id and r.get("course") == course_id):
            existing_idx = i
            break

    # Update or add rating
    new_rating = {"student_id": learner_id, "course": course_id, "rating": float(rating)}
    if existing_idx is not None:
        ratings[existing_idx] = new_rating
    else:
        ratings.append(new_rating)

    data["ratings"] = ratings

    # Save back to file
    with open(ratings_path, 'w') as f:
        json.dump(data, f, indent=2)


def get_user_ratings_for_cf(learner_id: str, ratings_dict: dict) -> list:
    """Convert session ratings dict to list format for CF."""
    return [
        {"user_id": learner_id, "course_id": course_id, "rating": float(rating)}
        for course_id, rating in ratings_dict.items()
    ]


def run_async(coro):
    """Run async function in Streamlit."""
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


# ============================================================================
# Page Config
# ============================================================================

st.set_page_config(
    page_title="E-Learning Multi-Agent System",
    page_icon="📚",
    layout="wide"
)

st.title("📚 E-Learning Multi-Agent System")
st.markdown("*Personalized learning recommendations with Explainable AI*")

# ============================================================================
# Sidebar - Learner Profile
# ============================================================================

st.sidebar.header("👤 Learner Profile")

learner_id = st.sidebar.text_input("Learner ID", value="demo_student")

# Profile mode toggle
profile_mode = st.sidebar.radio(
    "Profile Input Mode",
    options=["Direct Profile", "Interaction Features"],
    index=0,
    help="Direct: Set profile manually. Interaction: Use raw features for cluster-based profiling."
)

# Store in session state for use by orchestrator
use_interaction_profiling = profile_mode == "Interaction Features"

# Available courses from JSON
all_courses = load_courses_list()

completed_courses = st.sidebar.multiselect(
    "Completed Courses",
    options=all_courses,
    default=["python_basics", "math_basics"] if "python_basics" in all_courses else all_courses[:2]
)

# ============================================================================
# Optional Course Ratings
# ============================================================================

st.sidebar.markdown("---")
st.sidebar.subheader("⭐ Rate Courses (Optional)")
st.sidebar.caption("Rate completed courses to improve recommendations")

# Initialize ratings in session state
if "user_ratings" not in st.session_state:
    st.session_state.user_ratings = {}

# Show rating widgets for completed courses
if completed_courses:
    with st.sidebar.expander("Rate your completed courses", expanded=False):
        for course_id in completed_courses:
            # Get current rating from session state or default to 0
            current_rating = st.session_state.user_ratings.get(course_id, 0)
            rating = st.slider(
                f"{course_id}",
                min_value=0,
                max_value=5,
                value=current_rating,
                step=1,
                help="0 = Not rated, 1-5 = Your rating",
                key=f"rating_{course_id}"
            )
            if rating > 0:
                st.session_state.user_ratings[course_id] = rating
            elif course_id in st.session_state.user_ratings:
                del st.session_state.user_ratings[course_id]

        # Show current ratings summary
        if st.session_state.user_ratings:
            st.markdown("**Your ratings:**")
            for c_id, r in st.session_state.user_ratings.items():
                st.markdown(f"- {c_id}: {'⭐' * r}")

            # Save ratings button
            if st.button("💾 Save Ratings", key="save_ratings"):
                for c_id, rating in st.session_state.user_ratings.items():
                    save_user_rating(learner_id, c_id, rating)
                st.success("Ratings saved!")
else:
    st.sidebar.info("Select completed courses to rate them")

st.sidebar.markdown("---")

# Maps for converting string values to enums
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

engagement_level_map = {
    "low": EngagementLevel.LOW,
    "medium": EngagementLevel.MEDIUM,
    "high": EngagementLevel.HIGH,
}

if profile_mode == "Direct Profile":
    # Direct profile input - user sets characteristics manually
    st.sidebar.subheader("Profile Characteristics")

    learning_style = st.sidebar.selectbox(
        "Learning Style",
        options=["visual", "auditory", "reading_writing", "kinesthetic", "mixed"],
        index=0
    )

    current_level = st.sidebar.selectbox(
        "Current Level",
        options=["beginner", "intermediate", "advanced"],
        index=1
    )

    engagement_score = st.sidebar.slider(
        "Engagement Score",
        min_value=0.0,
        max_value=1.0,
        value=0.7,
        step=0.1
    )

    # Determine engagement level from score
    eng_level = "high" if engagement_score > 0.7 else "medium" if engagement_score > 0.3 else "low"

    profile = LearnerProfile(
        learner_id=learner_id,
        learning_style=style_map[learning_style],
        current_level=level_map[current_level],
        engagement_score=engagement_score,
        engagement_level=engagement_level_map[eng_level],
        completed_courses=completed_courses,
    )

else:
    # Interaction-based profiling - user enters raw interaction features
    st.sidebar.subheader("Interaction Features")
    st.sidebar.caption("Profile will be determined by the Profiling Agent based on these features")

    average_clicks = st.sidebar.number_input(
        "Average VLE Clicks",
        min_value=0,
        value=25,
        step=5,
        help="Average number of clicks per activity on Virtual Learning Environment"
    )

    avg_score = st.sidebar.slider(
        "Average Assessment Score (%)",
        min_value=0,
        max_value=100,
        value=65,
        step=5,
        help="Average score across all assessments"
    )

    num_assessments = st.sidebar.number_input(
        "Assessments Completed",
        min_value=0,
        value=5,
        step=1,
        help="Number of assessments completed"
    )

    studied_credits = st.sidebar.selectbox(
        "Studied Credits",
        options=[60, 120, 180, 240],
        index=1,
        help="Total credits being studied"
    )

    num_prev_attempts = st.sidebar.number_input(
        "Previous Attempts",
        min_value=0,
        max_value=5,
        value=0,
        step=1,
        help="Number of previous attempts at this course"
    )

    # Create StudentData with raw features - will be converted to LearnerProfile by profiling agent
    profile = StudentData(
        learner_id=learner_id,
        average_clicks=average_clicks,
        num_assessments=num_assessments,
        studied_credits=studied_credits,
        num_of_prev_attempts=num_prev_attempts,
        avg_score=avg_score,
        completed_courses=completed_courses
    )

# ============================================================================
# Initialize Session State for Learner Profile
# ============================================================================

if "learner_profile" not in st.session_state:
    st.session_state.learner_profile = None

if "profiling_explanation" not in st.session_state:
    st.session_state.profiling_explanation = None

# Initialize orchestrator
orchestrator = get_orchestrator()

# ============================================================================
# Handle Profile Based on Mode
# ============================================================================

# If using direct profile mode, save to session state
if profile_mode == "Direct Profile":
    st.session_state.learner_profile = profile
    st.session_state.profiling_explanation = None  # No analysis for direct profile

# ============================================================================
# Main Content - Tabs
# ============================================================================

tab0, tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "👤 Learning Profile",
    "🎯 Recommendations",
    "🗺️ Learning Path",
    "📖 Learn Topic",
    "💬 Chat",
    "ℹ️ About"
])

# ============================================================================
# Tab 0: Learning Profile
# ============================================================================

with tab0:
    st.header("Learning Profile")

    if profile_mode == "Direct Profile":
        # Show the direct profile
        st.success("Using Direct Profile Mode")

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Profile Characteristics")
            st.markdown(f"**Learner ID:** {profile.learner_id}")
            st.markdown(f"**Learning Style:** {profile.learning_style.value if profile.learning_style else 'Not set'}")
            st.markdown(f"**Current Level:** {profile.current_level.value if profile.current_level else 'Not set'}")
            st.markdown(f"**Engagement Score:** {profile.engagement_score:.2f}")
            st.markdown(f"**Engagement Level:** {profile.engagement_level.value if profile.engagement_level else 'Not set'}")

        with col2:
            st.subheader("Progress")
            st.markdown(f"**Completed Courses:** {len(profile.completed_courses)}")
            if profile.completed_courses:
                for course in profile.completed_courses:
                    st.markdown(f"- {course}")

        st.info("You are using direct profile input. Your profile characteristics are set manually.")

    else:
        # Show interaction features and analyze button
        st.info("Using Interaction Features Mode - Click 'Analyze Profile' to generate your learner profile")

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Your Interaction Features")
            st.markdown(f"**Average VLE Clicks:** {profile.average_clicks}")
            st.markdown(f"**Average Score:** {profile.avg_score}%")
            st.markdown(f"**Assessments Completed:** {profile.num_assessments}")
            st.markdown(f"**Studied Credits:** {profile.studied_credits}")
            st.markdown(f"**Previous Attempts:** {profile.num_of_prev_attempts}")

        with col2:
            st.subheader("Completed Courses")
            if profile.completed_courses:
                for course in profile.completed_courses:
                    st.markdown(f"- {course}")
            else:
                st.markdown("*No courses completed yet*")

        st.markdown("---")

        # Analyze Profile button
        if st.button("🔍 Analyze Profile", type="primary", key="analyze_profile"):
            with st.spinner("Analyzing your learning profile..."):
                result = run_async(orchestrator.process({
                    "action": "profile",
                    "student_data": profile
                }))

            if "error" in result:
                st.error(result["error"])
            else:
                # Save the profile to session state
                st.session_state.learner_profile = result.get("profile")
                st.session_state.profiling_explanation = result.get("profiling_explanation")
                st.success("Profile analyzed successfully!")
                st.rerun()

        # Show analyzed profile if available
        if st.session_state.learner_profile and profile_mode == "Interaction Features":
            st.markdown("---")
            st.subheader("Your Analyzed Profile")

            learner_profile = st.session_state.learner_profile

            col1, col2 = st.columns(2)

            with col1:
                st.markdown("**Profile Characteristics:**")
                st.markdown(f"- **Cluster:** {learner_profile.cluster_name or 'Unknown'} (ID: {learner_profile.cluster_id})")
                st.markdown(f"- **Learning Style:** {learner_profile.learning_style.value if learner_profile.learning_style else 'Mixed'}")
                st.markdown(f"- **Current Level:** {learner_profile.current_level.value if learner_profile.current_level else 'Intermediate'}")
                st.markdown(f"- **Engagement Level:** {learner_profile.engagement_level.value if learner_profile.engagement_level else 'Medium'}")
                st.markdown(f"- **Engagement Score:** {learner_profile.engagement_score:.2f}")

            with col2:
                st.markdown("**Profiling Explanation:**")
                if st.session_state.profiling_explanation:
                    explanation = st.session_state.profiling_explanation
                    if "summary" in explanation:
                        st.info(explanation["summary"])
                    if "features" in explanation:
                        st.markdown("**Key Factors:**")
                        for feature in explanation.get("features", [])[:3]:
                            importance_indicator = "↑" if feature.get("importance", 0) > 0 else "↓"
                            st.markdown(f"- {feature.get('feature', 'Unknown')}: {feature.get('value', 0):.2f} {importance_indicator}")

            # Show detailed SHAP explanation in expander
            if st.session_state.profiling_explanation and "features" in st.session_state.profiling_explanation:
                with st.expander("View Detailed Explanation (SHAP Analysis)", expanded=False):
                    explanation = st.session_state.profiling_explanation
                    st.markdown(f"**Method:** {explanation.get('method', 'Profile SHAP')}")
                    st.markdown(f"**Cluster:** {explanation.get('cluster_name', 'Unknown')}")

                    st.markdown("**Feature Importance:**")
                    for feature in explanation.get("features", []):
                        col_f, col_v, col_i = st.columns([2, 1, 2])
                        with col_f:
                            st.markdown(f"**{feature.get('feature', 'Unknown')}**")
                        with col_v:
                            st.markdown(f"{feature.get('value', 0):.2f}")
                        with col_i:
                            importance = feature.get('importance', 0)
                            bar_color = "green" if importance > 0 else "red"
                            st.markdown(f":{bar_color}[{'█' * min(int(abs(importance) * 10), 10)}] {importance:.3f}")

                    if "clustering_features_used" in explanation:
                        st.markdown(f"**Features Used:** {', '.join(explanation['clustering_features_used'])}")

# ============================================================================
# Tab 1: Recommendations
# ============================================================================

with tab1:
    st.header("Course Recommendations")

    # Check if profile is available
    active_profile = st.session_state.learner_profile

    if not active_profile and profile_mode == "Interaction Features":
        st.warning("Please analyze your profile first in the 'Learning Profile' tab.")
    else:
        if not active_profile:
            active_profile = profile  # Use direct profile

        col1, col2 = st.columns([2, 1])

        with col1:
            num_recs = st.slider("Number of recommendations", 1, 5, 3)

        with col2:
            get_recs = st.button("Get Recommendations", type="primary", key="get_recs")

        if get_recs:
            with st.spinner("Generating recommendations..."):
                # Prepare input with LearnerProfile
                input_data = {
                    "action": "recommend",
                    "profile": active_profile,
                    "completed": set(completed_courses),
                    "num_recommendations": num_recs
                }

                # Include user ratings for collaborative filtering
                if st.session_state.user_ratings:
                    input_data["user_ratings"] = get_user_ratings_for_cf(
                        learner_id, st.session_state.user_ratings
                    )

                result = run_async(orchestrator.process(input_data))

            if "error" in result:
                st.error(result["error"])
            else:
                st.success("Recommendations generated!")

                for rec in result.get("recommendations", []):
                    with st.expander(f"📚 {rec['title']} ({rec['difficulty']})", expanded=True):
                        col1, col2 = st.columns([3, 1])

                        with col1:
                            st.markdown(f"**Topics:** {', '.join(rec.get('topics', []))}")
                            st.markdown(f"**Explanation:** {rec.get('explanation', 'N/A')}")

                        with col2:
                            cf_score = rec.get('cf_score', 0)
                            profile_match = rec.get('profile_match_score')
                            # CF score is 0–5 → percentage; profile_match is 0–1 → percentage
                            cf_pct = (cf_score / 5.0 * 100) if isinstance(cf_score, (int, float)) else None
                            pm_pct = (profile_match * 100) if isinstance(profile_match, (int, float)) else None
                            st.metric("CF Score", f"{cf_pct:.0f}%" if cf_pct is not None else str(cf_score))
                            st.metric("Profile Match Score", f"{pm_pct:.0f}%" if pm_pct is not None else (str(profile_match) if profile_match is not None else "N/A"))

# ============================================================================
# Tab 2: Learning Path
# ============================================================================

with tab2:
    st.header("Learning Path Planner")

    # Check if profile is available
    active_profile = st.session_state.learner_profile

    if not active_profile and profile_mode == "Interaction Features":
        st.warning("Please analyze your profile first in the 'Learning Profile' tab.")
    else:
        if not active_profile:
            active_profile = profile  # Use direct profile

        goal_options = [c for c in all_courses if c not in completed_courses]

        if goal_options:
            goal = st.selectbox("Select your learning goal", options=goal_options)

            if st.button("Create Learning Path", type="primary", key="create_path"):
                with st.spinner("Planning your learning path..."):
                    # Prepare input with LearnerProfile
                    input_data = {
                        "action": "plan",
                        "profile": active_profile,
                        "goal": goal,
                        "completed": set(completed_courses)
                    }

                    result = run_async(orchestrator.process(input_data))

                if "error" in result:
                    st.error(result["error"])
                else:
                    st.success(f"Path to **{result.get('goal')}** created!")

                    col1, col2, col3 = st.columns(3)
                    col1.metric("Total Courses", result.get('total_courses', 0))
                    col2.metric("Total Hours", result.get('total_hours', 0))
                    col3.metric("Courses Completed", len(completed_courses))

                    st.subheader("Your Learning Path")

                    for i, course in enumerate(result.get("path", []), 1):
                        with st.container():
                            st.markdown(f"""
                            **{i}. {course['title']}**
                            - Difficulty: {course['difficulty']}
                            - Duration: {course['duration_hours']} hours
                            """)

                    if result.get("adaptations"):
                        st.subheader("💡 Personalized Tips")
                        for tip in result["adaptations"]:
                            st.info(tip)

                    if result.get("path_explanation"):
                        st.subheader("Path Explanation")
                        st.write(result["path_explanation"])
                    if result.get("reasoning_steps"):
                        with st.expander("Reasoning steps"):
                            for step in result["reasoning_steps"]:
                                st.write(step)
        else:
            st.info("You've completed all available courses! 🎉")

# ============================================================================
# Tab 3: Learn Topic
# ============================================================================

with tab3:
    st.header("Learn a Topic")

    # Check if profile is available
    active_profile = st.session_state.learner_profile

    if not active_profile and profile_mode == "Interaction Features":
        st.warning("Please analyze your profile first in the 'Learning Profile' tab.")
    else:
        if not active_profile:
            active_profile = profile  # Use direct profile

        topic = st.text_input("Enter a topic to learn", value="machine learning basics")
        include_quiz = st.checkbox("Include Quiz", value=True)

        if st.button("Generate Learning Content", type="primary", key="gen_content"):
            with st.spinner("Generating personalized content..."):
                # Prepare input with LearnerProfile
                input_data = {
                    "action": "learn",
                    "profile": active_profile,
                    "topic": topic,
                    "include_quiz": include_quiz
                }

                result = run_async(orchestrator.process(input_data))

            if "error" in result:
                st.error(result["error"])
            else:
                st.success("Content generated!")

                # Content
                content = result.get("content", {})
                st.subheader(f"📖 {topic}")
                st.markdown(content.get("content", "No content generated"))

                # Quiz
                if include_quiz and result.get("quiz"):
                    st.subheader("📝 Quiz")
                    quiz = result.get("quiz", {})

                    for i, q in enumerate(quiz.get("questions", []), 1):
                        if isinstance(q, dict) and "question" in q:
                            with st.expander(f"Question {i}", expanded=True):
                                st.markdown(f"**{q['question']}**")

                                options = q.get("options", {})
                                for key, val in options.items():
                                    st.markdown(f"  {key}) {val}")

                                if st.checkbox(f"Show Answer (Q{i})", key=f"ans_{i}"):
                                    st.success(f"Correct: {q.get('correct', 'N/A')}")
                                    st.info(f"Explanation: {q.get('explanation', 'N/A')}")


# ============================================================================
# Tab 4: Chat
# ============================================================================

with tab4:
    st.header("Chat with Learning Assistant")

    # Check if profile is available
    active_profile = st.session_state.learner_profile

    if not active_profile and profile_mode == "Interaction Features":
        st.warning("Please analyze your profile first in the 'Learning Profile' tab.")
    else:
        if not active_profile:
            active_profile = profile  # Use direct profile

        # Initialize chat history
        if "messages" not in st.session_state:
            st.session_state.messages = []

        # Display chat history
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        # Chat input
        if prompt := st.chat_input("Ask me anything about learning..."):
            # Add user message
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            # Get response
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    # Use LearnerProfile for chat
                    result = run_async(orchestrator.chat(
                        profile=active_profile,
                        message=prompt,
                        completed=set(completed_courses)
                    ))

                # Format response
                if "error" in result:
                    response = f"Sorry, I encountered an error: {result['error']}"
                elif "recommendations" in result:
                    response = "Here are my recommendations:\n\n"
                    for rec in result["recommendations"][:3]:
                        response += f"- **{rec['title']}** ({rec['difficulty']})\n"
                        if rec.get('explanation'):
                            response += f"  {rec['explanation'][:100]}...\n\n"
                elif "content" in result:
                    response = f"Here's what I found about **{result.get('topic', 'your topic')}**:\n\n"
                    response += result["content"].get("content", "")[:500] + "..."
                elif "questions" in result:
                    response = f"Here's a quiz with {len(result.get('questions', []))} questions!"
                else:
                    response = "I've processed your request. Check the other tabs for detailed results!"

                st.markdown(response)

            st.session_state.messages.append({"role": "assistant", "content": response})

        # Clear chat button
        if st.button("Clear Chat"):
            st.session_state.messages = []
            st.rerun()

# ============================================================================
# Tab 5: About
# ============================================================================

with tab5:
    st.header("About This System")

    st.markdown("""
    ## E-Learning Multi-Agent System

    This system combines **Generative AI** and **Explainable AI (XAI)** to provide
    personalized, explainable learning recommendations.

    ### Architecture

    ```
    ┌─────────────────────────────────────────────────────────────────┐
    │                      ORCHESTRATOR                                │
    └─────────────────────────────────────────────────────────────────┘
             │           │           │           │           │
             ▼           ▼           ▼           ▼           ▼
    ┌─────────────┐ ┌─────────────┐ ┌─────────────┐ ┌─────────────┐ ┌─────────────┐
    │  Profiling  │ │    Path     │ │   Content   │ │Recommendation│ │     XAI     │
    │   Agent     │ │  Planning   │ │  Generator  │ │    Agent     │ │    Agent    │
    └─────────────┘ └─────────────┘ └─────────────┘ └─────────────┘ └─────────────┘
    ```

    ### Agents

    | Agent | Role |
    |-------|------|
    | **Profiling Agent** | Analyzes learner profile using cluster-based approach |
    | **Path Planning Agent** | Creates personalized learning paths |
    | **Content Generator** | Generates content using LLM + RAG |
    | **Recommendation Agent** | Hybrid filtering for course recommendations |
    | **XAI Agent** | Explains decisions with feature importance and reasoning chains |
    | **Orchestrator** | Coordinates all agents via LangGraph |

    ### XAI Methods

    - **Feature Importance**: Shows which profile features influenced recommendations
    - **Reasoning Chains**: Step-by-step decision logic
    - **Natural Language Explanations**: LLM-generated human-readable explanations

    ### Profiling System

    The system uses **cluster-based profiling** from OULAD interaction data:
    - Students are clustered into 6 groups based on VLE clicks, assessment scores, etc.
    - Each cluster has predefined characteristics (level, learning style, engagement)
    - Run `python setup_clusters.py` to generate clusters from OULAD data

    ### Technologies

    - **LLM**: OpenAI GPT-4o-mini
    - **RAG**: ChromaDB for vector storage
    - **API**: FastAPI
    - **UI**: Streamlit
    """)

    st.markdown("---")
    st.markdown("*Built for educational purposes - E-Learning Multi-Agent System*")
