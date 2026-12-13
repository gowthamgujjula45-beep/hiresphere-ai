from src.career_insights import (
    load_dataset,
    get_popular_jobs,
    get_top_locations,
    get_top_skills,
    get_experience_distribution
)
from src.career_insights import (
    load_dataset,
    get_popular_jobs,
    get_top_locations,
    get_top_skills,
    get_experience_distribution
)
from src.interview_prep import INTERVIEW_QUESTIONS
from flask import Flask, render_template, request
from pypdf import PdfReader
from io import BytesIO

# Project imports
from src.job_recommender import recommend_jobs
from src.skill_gap import detect_skill_gap, JOB_SKILLS
from src.career_roadmap import get_roadmap


app = Flask(
    __name__,
    template_folder="templates",
    static_folder="static"
)


# =====================================
# HOME PAGE
# =====================================

@app.route("/")
def home():
    return render_template("index.html")


# =====================================
# RESUME ANALYZER
# =====================================

@app.route("/resume", methods=["GET", "POST"])
def resume():

    if request.method == "POST":

        uploaded_file = request.files.get("resume")

        if not uploaded_file or uploaded_file.filename == "":
            return "Please select a PDF resume."

        if not uploaded_file.filename.lower().endswith(".pdf"):
            return "Only PDF files are supported."

        try:
            pdf = PdfReader(BytesIO(uploaded_file.read()))

            resume_text = ""

            for page in pdf.pages:
                resume_text += page.extract_text() or ""

            if not resume_text.strip():
                return "No readable text found in this PDF."

            return render_template(
                "resume_result.html",
                resume_text=resume_text
            )

        except Exception as error:
            return f"Resume analysis error: {error}"

    return render_template("resume.html")


# =====================================
# JOB MATCH FINDER
# =====================================

@app.route("/jobs", methods=["GET", "POST"])
def jobs():

    if request.method == "POST":

        resume_text = request.form.get(
            "resume_text", ""
        ).strip()

        if not resume_text:
            return "Please enter your resume text."

        try:
            result = recommend_jobs(
                resume_text,
                top_n=5
            )

            jobs_list = result.to_dict(
                orient="records"
            )

            return render_template(
                "jobs_result.html",
                jobs=jobs_list
            )

        except Exception as error:
            return f"Job recommendation error: {error}"

    return render_template("jobs.html")


# =====================================
# SKILL GAP DETECTOR
# =====================================

@app.route("/skills", methods=["GET", "POST"])
def skills():

    if request.method == "POST":

        resume_text = request.form.get(
            "resume_text", ""
        ).strip()

        target_role = request.form.get(
            "target_role", ""
        ).strip()

        if not resume_text:
            return "Please enter your resume text."

        if target_role not in JOB_SKILLS:
            return "Please select a valid job role."

        try:
            matched_skills, missing_skills, match_percentage = detect_skill_gap(
                resume_text,
                target_role
            )

            return render_template(
                "skills_result.html",
                target_role=target_role,
                matched_skills=matched_skills,
                missing_skills=missing_skills,
                match_percentage=match_percentage
            )

        except Exception as error:
            return f"Skill gap detection error: {error}"

    return render_template("skills.html")


# =====================================
# CAREER ROADMAP
# =====================================

@app.route("/roadmap", methods=["GET", "POST"])
def roadmap():

    if request.method == "POST":

        resume_text = request.form.get(
            "resume_text", ""
        ).strip()

        target_role = request.form.get(
            "target_role", ""
        ).strip()

        if not resume_text:
            return "Please enter your resume text."

        if target_role not in JOB_SKILLS:
            return "Please select a valid job role."

        try:
            matched_skills, missing_skills, match_percentage = detect_skill_gap(
                resume_text,
                target_role
            )

            roadmap_steps = get_roadmap(
                target_role,
                missing_skills
            )

            return render_template(
                "roadmap_result.html",
                target_role=target_role,
                matched_skills=matched_skills,
                missing_skills=missing_skills,
                match_percentage=match_percentage,
                roadmap_steps=roadmap_steps
            )

        except Exception as error:
            return f"Career roadmap error: {error}"

    return render_template("roadmap.html")



# =====================================
# INTERVIEW PREPARATION
# =====================================

@app.route("/interview", methods=["GET", "POST"])
def interview():

    if request.method == "POST":

        target_role = request.form.get(
            "target_role", ""
        ).strip()

        category = request.form.get(
            "category", ""
        ).strip()

        if target_role not in INTERVIEW_QUESTIONS:
            return "Please select a valid job role."

        if category not in ["Technical", "HR", "Both"]:
            return "Please select a valid interview category."

        try:

            if category == "Both":

                technical_questions = INTERVIEW_QUESTIONS[
                    target_role
                ]["Technical"]

                hr_questions = INTERVIEW_QUESTIONS[
                    target_role
                ]["HR"]

                questions = (
                    technical_questions + hr_questions
                )

            else:

                questions = INTERVIEW_QUESTIONS[
                    target_role
                ][category]

            return render_template(
                "interview_result.html",
                target_role=target_role,
                category=category,
                questions=questions
            )

        except Exception as error:
            return f"Interview preparation error: {error}"

    return render_template("interview.html")

# =====================================
# CAREER INSIGHTS
# =====================================

@app.route("/insights")
def insights():

    try:
        jobs = load_dataset()

        popular_jobs = get_popular_jobs(
            jobs, top_n=10
        )

        top_locations = get_top_locations(
            jobs, top_n=10
        )

        top_skills = get_top_skills(
            jobs, top_n=10
        )

        experience_data = get_experience_distribution(
            jobs
        )

        return render_template(
            "insights.html",
            total_jobs=len(jobs),
            popular_jobs=popular_jobs.to_dict(),
            top_locations=top_locations.to_dict(),
            top_skills=top_skills.to_dict(),
            experience_data=experience_data.to_dict()
        )

    except Exception as error:
        return f"Career insights error: {error}"



       


# =====================================
# RUN FLASK APPLICATION
# =====================================

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5001,
        debug=True,
        use_reloader=False
    )
