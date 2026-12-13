
import streamlit as st
import tempfile
import os

from src.resume_parser import extract_resume_text
from src.skill_extractor import extract_skills
from src.job_recommender import recommend_jobs
from src.skill_gap import JOB_SKILLS, detect_skill_gap


# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="HireSphere AI",
    page_icon="🎓",
    layout="wide"
)


# --------------------------------
# HEADER
# --------------------------------

st.title("🎯 HireSphere AI")

st.write(
    "Your intelligent AI-powered career guidance platform."
)


# --------------------------------
# SIDEBAR NAVIGATION
# --------------------------------

st.sidebar.title("HireSphere AI")

menu = st.sidebar.selectbox(
    "Select Feature",
    [
        "Dashboard",
        "Resume Analyzer",
        "Job Match Finder",
        "Skill Gap Detector",
        "Career Roadmap",
        "Interview Preparation",
        "Career Insights"
    ]
)


# --------------------------------
# DASHBOARD
# --------------------------------

if menu == "Dashboard":

    st.header("Welcome to HireSphere AI")

    st.write(
        "Analyze resumes, discover matching jobs "
        "and improve your career skills."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Career Features", "6")
    col2.metric("Job Dataset", "Naukri")
    col3.metric("Platform", "AI Career Guidance")

    st.subheader("Available Features")

    st.markdown("""
    1. 📄 Resume Analyzer
    2. 💼 Job Match Finder
    3. 🎯 Skill Gap Detector
    4. 🗺️ Career Roadmap
    5. 💬 Interview Preparation
    6. 📊 Career Insights
    """)


# --------------------------------
# RESUME ANALYZER
# --------------------------------

elif menu == "Resume Analyzer":

    st.header("📄 Resume Analyzer")

    uploaded_file = st.file_uploader(
        "Upload your resume",
        type=["pdf", "docx"]
    )

    if uploaded_file is not None:

        if st.button("Analyze Resume"):

            temp_path = None

            try:

                extension = os.path.splitext(
                    uploaded_file.name
                )[1]

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=extension
                ) as temp_file:

                    temp_file.write(
                        uploaded_file.getvalue()
                    )

                    temp_path = temp_file.name

                with st.spinner("Analyzing resume..."):

                    resume_text = extract_resume_text(
                        temp_path
                    )

                    skills = extract_skills(
                        resume_text
                    )

                if not resume_text.strip():

                    st.warning(
                        "No readable text found in this resume."
                    )

                else:

                    st.subheader("Extracted Resume Text")

                    st.text_area(
                        "Resume Content",
                        resume_text,
                        height=250
                    )

                    st.subheader("Detected Skills")

                    if skills:
                        st.write(skills)
                    else:
                        st.warning(
                            "No matching skills detected."
                        )

                    st.success(
                        "Resume analysis completed!"
                    )

            except Exception as error:

                st.error(
                    f"Resume analysis failed: {error}"
                )

            finally:

                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)


# --------------------------------
# JOB MATCH FINDER
# --------------------------------

elif menu == "Job Match Finder":

    st.header("💼 Job Match Finder")

    resume_text = st.text_area(
        "Paste your resume text",
        height=250,
        placeholder="Enter your resume details..."
    )

    top_n = st.slider(
        "Number of job recommendations",
        min_value=1,
        max_value=10,
        value=5
    )

    if st.button("Find Matching Jobs"):

        if not resume_text.strip():

            st.warning(
                "Please enter your resume text."
            )

        else:

            try:

                with st.spinner(
                    "Finding matching jobs..."
                ):

                    results = recommend_jobs(
                        resume_text,
                        top_n
                    )

                st.subheader("Recommended Jobs")

                st.dataframe(
                    results,
                    use_container_width=True
                )

                st.success(
                    "Job recommendations completed!"
                )

                st.caption(
                    "Match scores represent text similarity, "
                    "not the probability of getting hired."
                )

            except Exception as error:

                st.error(
                    f"Job recommendation failed: {error}"
                )


# --------------------------------
# SKILL GAP DETECTOR
# --------------------------------

elif menu == "Skill Gap Detector":

    st.header("🎯 Skill Gap Detector")

    resume_text = st.text_area(
        "Paste your resume text",
        height=200
    )

    target_role = st.selectbox(
        "Select your target job role",
        list(JOB_SKILLS.keys())
    )

    if st.button("Analyze Skill Gap"):

        if not resume_text.strip():

            st.warning("Please enter resume text.")

        else:

            try:

                matched, missing, percentage = (
                    detect_skill_gap(
                        resume_text,
                        target_role
                    )
                )

                st.subheader("Skill Gap Results")

                st.metric(
                    "Skill Match",
                    f"{percentage:.2f}%"
                )

                st.progress(
                    max(0.0, min(1.0, percentage / 100))
                )

                col1, col2 = st.columns(2)

                with col1:

                    st.subheader("Matched Skills")
                    st.write(matched if matched else "None")

                with col2:

                    st.subheader("Missing Skills")
                    st.write(missing if missing else "None")

                st.success(
                    "Skill gap analysis completed!"
                )

            except Exception as error:

                st.error(
                    f"Skill gap analysis failed: {error}"
                )


# --------------------------------
# CAREER ROADMAP
# --------------------------------

elif menu == "Career Roadmap":
    st.header("🗺️ Career Roadmap")

    resume_text = st.text_area(
        "Paste your resume text",
        height=200
    )

    target_role = st.selectbox(
        "Select your target role",
        list(JOB_SKILLS.keys())
    )

    if st.button("Generate Career Roadmap"):
        if resume_text.strip():
            matched, missing, percentage = detect_skill_gap(
                resume_text, target_role
            )

            from src.career_roadmap import get_roadmap

            roadmap = get_roadmap(target_role, missing)

            st.subheader("Your Learning Roadmap")
            st.metric("Current Skill Match", f"{percentage}%")

            for item in roadmap:
                st.write(f"### Step {item['step']}: {item['skill']}")
                st.write(item["learning_goal"])
        else:
            st.warning("Please paste your resume text.")

    st.header("🗺️ Career Roadmap")

    st.info(
        "Career Roadmap module is ready for integration. "
        "We will connect its learning plan in the next step."
    )


# --------------------------------
# INTERVIEW PREPARATION
# --------------------------------

elif menu == "Interview Preparation":

    from src.interview_prep import INTERVIEW_QUESTIONS

    st.header("💬 Interview Preparation")
    st.write("Prepare for technical and HR interviews based on your target role.")

    role = st.selectbox(
        "Select your target job role",
        list(INTERVIEW_QUESTIONS.keys())
    )

    category = st.selectbox(
        "Select interview category",
        ["Technical", "HR", "Both"]
    )

    if st.button("Generate Interview Questions"):

        questions_data = INTERVIEW_QUESTIONS[role]

        st.subheader(f"{role} Interview Questions")

        if category in ["Technical", "Both"]:
            st.markdown("### Technical Questions")

            for index, item in enumerate(questions_data["Technical"], start=1):
                with st.expander(f"Question {index}: {item['question']}"):
                    st.write("**Suggested Answer:**")
                    st.write(item["answer"])

        if category in ["HR", "Both"]:
            st.markdown("### HR Questions")

            for index, item in enumerate(questions_data["HR"], start=1):
                with st.expander(f"Question {index}: {item['question']}"):
                    st.write("**Suggested Answer:**")
                    st.write(item["answer"])


# --------------------------------
# CAREER INSIGHTS
# --------------------------------


elif menu == "Career Insights":

    from src.career_insights import (
        load_dataset,
        get_popular_jobs,
        get_top_locations,
        get_top_skills,
        get_experience_distribution,
        create_bar_chart
    )

    st.header("📊 Career Insights")
    st.write("Explore job market trends using the Naukri dataset.")

    if st.button("Generate Career Insights"):

        try:
            jobs = load_dataset()

            st.success(f"Loaded {len(jobs)} job records")

            st.subheader("1. Popular Job Roles")
            popular = get_popular_jobs(jobs, 10)
            st.bar_chart(popular)

            st.subheader("2. Top Hiring Locations")
            locations = get_top_locations(jobs, 10)
            st.bar_chart(locations)

            st.subheader("3. Frequently Appearing Skill Terms")
            skills = get_top_skills(jobs, 10)
            st.bar_chart(skills)

            st.subheader("4. Experience Distribution")
            experience = get_experience_distribution(jobs)
            st.bar_chart(experience)

            st.caption(
                "Insights are based on the historical Naukri dataset, "
                "not live job-market statistics."
            )

        except Exception as e:
            st.error(f"Error generating insights: {e}")



# --------------------------------
# FOOTER
# --------------------------------

st.sidebar.markdown("---")

st.sidebar.caption(
    "HireSphere AI | Internship Project"
)
