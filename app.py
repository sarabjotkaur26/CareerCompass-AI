from flask import Flask, render_template, request, session, send_file
import joblib
import pandas as pd
import numpy as np
import os
from io import BytesIO

# ReportLab
from reportlab.lib.pagesizes import A4
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)
from reportlab.lib import colors
from reportlab.lib.styles import (
    getSampleStyleSheet,
    ParagraphStyle
)
from reportlab.lib.enums import TA_CENTER


# ============================================================
# CAREERCOMPASS AI
# FLASK APPLICATION
# ============================================================

app = Flask(__name__)

# Secret key required for session
app.secret_key = "CareerCompassAI_Report_Secret_Key_2026"


# ============================================================
# BASE DIRECTORY
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)


# ============================================================
# MODEL FILE
# ============================================================

MODEL_PATH = os.path.join(
    BASE_DIR,
    "career_prediction_model.joblib"
)


# ============================================================
# MODEL INFORMATION FILE
# ============================================================

MODEL_INFO_PATH = os.path.join(
    BASE_DIR,
    "model_info.joblib"
)


# ============================================================
# LOAD MODEL
# ============================================================

try:

    model = joblib.load(MODEL_PATH)

    print("=" * 60)
    print("CAREERCOMPASS AI")
    print("MODEL LOADED SUCCESSFULLY")
    print("=" * 60)

except Exception as e:

    model = None

    print("=" * 60)
    print("MODEL LOADING ERROR")
    print("=" * 60)
    print(e)
    print("=" * 60)


# ============================================================
# LOAD MODEL INFORMATION
# ============================================================

model_info = None

if os.path.exists(MODEL_INFO_PATH):

    try:

        model_info = joblib.load(
            MODEL_INFO_PATH
        )

        print(
            "Model information loaded successfully."
        )

    except Exception as e:

        print(
            "Could not load model_info.joblib:"
        )

        print(e)


# ============================================================
# FEATURE COLUMNS
# ============================================================

FEATURE_COLUMNS = [

    "Age",
    "Gender",
    "Degree",
    "Branch",
    "Semester",
    "CGPA",
    "Python",
    "SQL",
    "Java",
    "C++",
    "HTML_CSS",
    "Machine_Learning",
    "Git_GitHub",
    "Communication",
    "English_Communication",
    "Problem_Solving",
    "Teamwork",
    "Creativity",
    "Aptitude_Level",
    "Interest",
    "Projects",
    "Internship",
    "Certifications"

]


# ============================================================
# LEVEL MAPPING
# ============================================================

LEVEL_MAPPING = {

    "Beginner": 0,
    "Intermediate": 1,
    "Advanced": 2

}


# ============================================================
# GENDER MAPPING
# ============================================================

GENDER_MAPPING = {

    "Male": 0,
    "Female": 1,
    "Other": 2

}


# ============================================================
# PROJECT MAPPING
# ============================================================

PROJECT_MAPPING = {

    "0": 0,
    "1": 1,
    "2": 2,
    "3": 3

}


# ============================================================
# INTERNSHIP MAPPING
# ============================================================

INTERNSHIP_MAPPING = {

    "0": 0,
    "1": 1

}


# ============================================================
# CERTIFICATION MAPPING
# ============================================================

CERTIFICATION_MAPPING = {

    "0": 0,
    "1": 1,
    "2": 2,
    "3": 3

}


# ============================================================
# TEXT CLEANING
# ============================================================

def clean_text(value):

    if value is None:

        return ""

    return str(value).strip()


# ============================================================
# SAFE FLOAT
# ============================================================

def safe_float(value, default=0.0):

    try:

        value = clean_text(value)

        if value == "":

            return default

        return float(value)

    except Exception:

        return default


# ============================================================
# SAFE INTEGER
# ============================================================

def safe_int(value, default=0):

    try:

        value = clean_text(value)

        if value == "":

            return default

        return int(float(value))

    except Exception:

        return default


# ============================================================
# GET FORM VALUE
# ============================================================

def get_value(name):

    value = request.form.get(
        name,
        ""
    )

    return clean_text(value)


# ============================================================
# ENCODE LEVEL
# ============================================================

def encode_level(value):

    value = clean_text(value)

    if value in LEVEL_MAPPING:

        return LEVEL_MAPPING[value]

    try:

        return int(float(value))

    except Exception:

        return 0


# ============================================================
# ENCODE GENDER
# ============================================================

def encode_gender(value):

    value = clean_text(value)

    if value in GENDER_MAPPING:

        return GENDER_MAPPING[value]

    try:

        return int(float(value))

    except Exception:

        return 0


# ============================================================
# ENCODE PROJECTS
# ============================================================

def encode_projects(value):

    value = clean_text(value)

    if value in PROJECT_MAPPING:

        return PROJECT_MAPPING[value]

    if value.lower() in [

        "3+",
        "3+ projects",
        "3 or more"

    ]:

        return 3

    try:

        return int(float(value))

    except Exception:

        return 0


# ============================================================
# ENCODE INTERNSHIP
# ============================================================

def encode_internship(value):

    value = clean_text(value)

    if value in INTERNSHIP_MAPPING:

        return INTERNSHIP_MAPPING[value]

    if value.lower() in [

        "yes",
        "y",
        "true"

    ]:

        return 1

    if value.lower() in [

        "no",
        "n",
        "false"

    ]:

        return 0

    try:

        return int(float(value))

    except Exception:

        return 0


# ============================================================
# ENCODE CERTIFICATIONS
# ============================================================

def encode_certifications(value):

    value = clean_text(value)

    if value in CERTIFICATION_MAPPING:

        return CERTIFICATION_MAPPING[value]

    if value.lower() in [

        "3+",
        "3+ certifications",
        "3 or more"

    ]:

        return 3

    if value.lower() in [

        "none",
        "no",
        "0 certifications"

    ]:

        return 0

    try:

        return int(float(value))

    except Exception:

        return 0


# ============================================================
# ENCODE TEXT FEATURE
# ============================================================

def encode_text_feature(
    value,
    encoder=None
):

    value = clean_text(value)

    if encoder is not None:

        try:

            return int(
                encoder.transform(
                    [value]
                )[0]
            )

        except Exception:

            pass

    return value


# ============================================================
# HOME PAGE
# ============================================================

@app.route("/")
def home():

    return render_template(
        "index.html"
    )


# ============================================================
# FORM PAGE
# ============================================================

@app.route("/form")
def form():

    return render_template(
        "form.html"
    )


# ============================================================
# PREDICTION
# ============================================================

@app.route(
    "/predict",
    methods=["POST"]
)
def predict():

    try:

        # ----------------------------------------------------
        # CHECK MODEL
        # ----------------------------------------------------

        if model is None:

            return render_template(
                "result.html",
                error=(
                    "Career prediction model could not "
                    "be loaded. Please check the model file."
                )
            )


        # ----------------------------------------------------
        # GET FORM VALUES
        # ----------------------------------------------------

        age = safe_int(
            get_value("Age")
        )


        gender = get_value(
            "Gender"
        )


        degree = get_value(
            "Degree"
        )


        branch = get_value(
            "Branch"
        )


        semester = safe_int(
            get_value("Semester")
        )


        cgpa = safe_float(
            get_value("CGPA")
        )


        # ----------------------------------------------------
        # SKILLS
        # ----------------------------------------------------

        python_original = get_value("Python")

        sql_original = get_value("SQL")

        java_original = get_value("Java")

        cpp_original = get_value("C++")

        html_css_original = get_value(
            "HTML_CSS"
        )

        machine_learning_original = get_value(
            "Machine_Learning"
        )

        git_github_original = get_value(
            "Git_GitHub"
        )

        communication_original = get_value(
            "Communication"
        )

        english_communication_original = get_value(
            "English_Communication"
        )

        problem_solving_original = get_value(
            "Problem_Solving"
        )

        teamwork_original = get_value(
            "Teamwork"
        )

        creativity_original = get_value(
            "Creativity"
        )

        aptitude_original = get_value(
            "Aptitude_Level"
        )


        # ----------------------------------------------------
        # ENCODE SKILLS
        # ----------------------------------------------------

        python_skill = encode_level(
            python_original
        )

        sql_skill = encode_level(
            sql_original
        )

        java_skill = encode_level(
            java_original
        )

        cpp_skill = encode_level(
            cpp_original
        )

        html_css = encode_level(
            html_css_original
        )

        machine_learning = encode_level(
            machine_learning_original
        )

        git_github = encode_level(
            git_github_original
        )

        communication = encode_level(
            communication_original
        )

        english_communication = encode_level(
            english_communication_original
        )

        problem_solving = encode_level(
            problem_solving_original
        )

        teamwork = encode_level(
            teamwork_original
        )

        creativity = encode_level(
            creativity_original
        )

        aptitude_level = encode_level(
            aptitude_original
        )


        # ----------------------------------------------------
        # OTHER VALUES
        # ----------------------------------------------------

        interest = get_value(
            "Interest"
        )


        projects_original = get_value(
            "Projects"
        )


        internship_original = get_value(
            "Internship"
        )


        certifications_original = get_value(
            "Certifications"
        )


        projects = encode_projects(
            projects_original
        )


        internship = encode_internship(
            internship_original
        )


        certifications = encode_certifications(
            certifications_original
        )


        # ----------------------------------------------------
        # VALIDATION
        # ----------------------------------------------------

        if age <= 0:

            age = 18


        if semester <= 0:

            semester = 1


        if cgpa < 0:

            cgpa = 0


        if cgpa > 10:

            cgpa = 10


        if gender == "":

            gender = "Other"


        if degree == "":

            degree = "Other"


        if branch == "":

            branch = "Other"


        if interest == "":

            interest = "Other"


        # ----------------------------------------------------
        # RAW DATA FOR MODEL
        # ----------------------------------------------------

        raw_data = {

            "Age": age,

            "Gender": gender,

            "Degree": degree,

            "Branch": branch,

            "Semester": semester,

            "CGPA": cgpa,

            "Python": python_skill,

            "SQL": sql_skill,

            "Java": java_skill,

            "C++": cpp_skill,

            "HTML_CSS": html_css,

            "Machine_Learning":
                machine_learning,

            "Git_GitHub":
                git_github,

            "Communication":
                communication,

            "English_Communication":
                english_communication,

            "Problem_Solving":
                problem_solving,

            "Teamwork":
                teamwork,

            "Creativity":
                creativity,

            "Aptitude_Level":
                aptitude_level,

            "Interest": interest,

            "Projects": projects,

            "Internship": internship,

            "Certifications":
                certifications

        }


        # ----------------------------------------------------
        # DISPLAY DATA
        # ----------------------------------------------------
        # This keeps the original values for the result page
        # and PDF report.

        display_data = {

            "Age": age,

            "Gender": gender,

            "Degree": degree,

            "Branch": branch,

            "Semester": semester,

            "CGPA": cgpa,

            "Python": python_original,

            "SQL": sql_original,

            "Java": java_original,

            "C++": cpp_original,

            "HTML_CSS":
                html_css_original,

            "Machine_Learning":
                machine_learning_original,

            "Git_GitHub":
                git_github_original,

            "Communication":
                communication_original,

            "English_Communication":
                english_communication_original,

            "Problem_Solving":
                problem_solving_original,

            "Teamwork":
                teamwork_original,

            "Creativity":
                creativity_original,

            "Aptitude_Level":
                aptitude_original,

            "Interest":
                interest,

            "Projects":
                projects_original,

            "Internship":
                internship_original,

            "Certifications":
                certifications_original

        }


        # ----------------------------------------------------
        # CREATE DATAFRAME
        # ----------------------------------------------------

        input_df = pd.DataFrame(
            [raw_data],
            columns=FEATURE_COLUMNS
        )


        # ----------------------------------------------------
        # MODEL INFO ENCODERS
        # ----------------------------------------------------

        if isinstance(
            model_info,
            dict
        ):

            encoders = model_info.get(
                "encoders",
                {}
            )


            for column in [

                "Gender",
                "Degree",
                "Branch",
                "Interest"

            ]:

                if column in encoders:

                    encoder = encoders[column]

                    try:

                        input_df[column] = (
                            encoder.transform(
                                input_df[column]
                            )
                        )

                    except Exception:

                        try:

                            input_df[column] = (
                                encoder.transform(
                                    [
                                        str(
                                            input_df[
                                                column
                                            ].iloc[0]
                                        )
                                    ]
                                )[0]
                            )

                        except Exception:

                            input_df[column] = 0


        # ----------------------------------------------------
        # NUMERIC COLUMNS
        # ----------------------------------------------------

        numeric_columns = [

            "Age",
            "Semester",
            "CGPA",
            "Python",
            "SQL",
            "Java",
            "C++",
            "HTML_CSS",
            "Machine_Learning",
            "Git_GitHub",
            "Communication",
            "English_Communication",
            "Problem_Solving",
            "Teamwork",
            "Creativity",
            "Aptitude_Level",
            "Projects",
            "Internship",
            "Certifications"

        ]


        # ----------------------------------------------------
        # CONVERT NUMERIC DATA
        # ----------------------------------------------------

        for column in numeric_columns:

            input_df[column] = pd.to_numeric(
                input_df[column],
                errors="coerce"
            )


        # ----------------------------------------------------
        # FILL MISSING NUMERIC VALUES
        # ----------------------------------------------------

        for column in numeric_columns:

            if input_df[column].isna().any():

                input_df[column] = (
                    input_df[column]
                    .fillna(0)
                )


        # ----------------------------------------------------
        # HANDLE OBJECT COLUMNS
        # ----------------------------------------------------

        for column in input_df.columns:

            if input_df[column].dtype == "object":

                input_df[column] = (
                    input_df[column]
                    .fillna("Other")
                    .astype(str)
                )


        # ----------------------------------------------------
        # PREDICTION
        # ----------------------------------------------------

        prediction = model.predict(
            input_df
        )


        # ----------------------------------------------------
        # GET CAREER
        # ----------------------------------------------------

        predicted_career = str(
            prediction[0]
        )


        # ----------------------------------------------------
        # CAREER ENCODER
        # ----------------------------------------------------

        if isinstance(
            model_info,
            dict
        ):

            career_encoder = model_info.get(
                "career_encoder",
                None
            )


            if career_encoder is not None:

                try:

                    predicted_career = (
                        career_encoder
                        .inverse_transform(
                            [
                                int(
                                    prediction[0]
                                )
                            ]
                        )[0]
                    )

                except Exception:

                    pass


        # ----------------------------------------------------
        # CONFIDENCE
        # ----------------------------------------------------

        confidence = 0


        if hasattr(
            model,
            "predict_proba"
        ):

            try:

                probabilities = (
                    model.predict_proba(
                        input_df
                    )
                )


                confidence = (
                    float(
                        np.max(
                            probabilities[0]
                        )
                    ) * 100
                )


            except Exception:

                confidence = 0


        confidence = round(
            confidence,
            2
        )


        # ----------------------------------------------------
        # SAVE REPORT DATA
        # ----------------------------------------------------

        session["report_data"] = {

            "prediction":
                predicted_career,

            "confidence":
                confidence,

            "user_data":
                display_data

        }


        # ----------------------------------------------------
        # RESULT PAGE
        # ----------------------------------------------------

        return render_template(

            "result.html",

            prediction=predicted_career,

            confidence=confidence,

            user_data=display_data

        )


    # ========================================================
    # ERROR HANDLING
    # ========================================================

    except Exception as e:

        print("=" * 60)
        print("PREDICTION ERROR")
        print("=" * 60)
        print(str(e))
        print("=" * 60)


        return render_template(

            "result.html",

            error=str(e)

        )


# ============================================================
# DOWNLOAD PDF REPORT
# ============================================================

@app.route("/download-report")
def download_report():

    try:

        # ----------------------------------------------------
        # GET SAVED REPORT
        # ----------------------------------------------------

        report_data = session.get(
            "report_data"
        )


        if not report_data:

            return (
                "No report available. "
                "Please complete the assessment first."
            )


        prediction = report_data.get(
            "prediction",
            "Not Available"
        )


        confidence = report_data.get(
            "confidence",
            0
        )


        user_data = report_data.get(
            "user_data",
            {}
        )


        # ----------------------------------------------------
        # PDF BUFFER
        # ----------------------------------------------------

        pdf_buffer = BytesIO()


        document = SimpleDocTemplate(

            pdf_buffer,

            pagesize=A4,

            rightMargin=45,

            leftMargin=45,

            topMargin=45,

            bottomMargin=45

        )


        # ----------------------------------------------------
        # STYLES
        # ----------------------------------------------------

        styles = getSampleStyleSheet()


        title_style = ParagraphStyle(

            "CareerCompassTitle",

            parent=styles["Title"],

            fontSize=25,

            leading=30,

            alignment=TA_CENTER,

            textColor=colors.HexColor(
                "#5B3FD3"
            ),

            spaceAfter=10

        )


        subtitle_style = ParagraphStyle(

            "CareerCompassSubtitle",

            parent=styles["Normal"],

            fontSize=11,

            leading=16,

            alignment=TA_CENTER,

            textColor=colors.HexColor(
                "#555555"
            ),

            spaceAfter=20

        )


        heading_style = ParagraphStyle(

            "CareerCompassHeading",

            parent=styles["Heading2"],

            fontSize=16,

            leading=20,

            textColor=colors.HexColor(
                "#5B3FD3"
            ),

            spaceBefore=15,

            spaceAfter=10

        )


        normal_style = ParagraphStyle(

            "CareerCompassNormal",

            parent=styles["Normal"],

            fontSize=10,

            leading=15,

            textColor=colors.HexColor(
                "#333333"
            )

        )


        career_style = ParagraphStyle(

            "CareerCompassCareer",

            parent=styles["Heading1"],

            fontSize=22,

            leading=28,

            alignment=TA_CENTER,

            textColor=colors.HexColor(
                "#4B2DB8"
            ),

            spaceAfter=10

        )


        # ----------------------------------------------------
        # STORY
        # ----------------------------------------------------

        story = []


        # ----------------------------------------------------
        # TITLE
        # ----------------------------------------------------

        story.append(
            Paragraph(
                "CareerCompass AI",
                title_style
            )
        )


        story.append(
            Paragraph(
                "AI-Powered Career Recommendation Report",
                subtitle_style
            )
        )


        # ----------------------------------------------------
        # CAREER
        # ----------------------------------------------------

        story.append(
            Paragraph(
                "Your Recommended Career",
                heading_style
            )
        )


        story.append(
            Paragraph(
                str(prediction),
                career_style
            )
        )


        story.append(
            Paragraph(
                f"<b>Prediction Confidence:</b> "
                f"{confidence}%",
                normal_style
            )
        )


        story.append(
            Spacer(1, 20)
        )


        # ----------------------------------------------------
        # ACADEMIC PROFILE
        # ----------------------------------------------------

        story.append(
            Paragraph(
                "Academic & Personal Profile",
                heading_style
            )
        )


        academic_data = [

            ["Field", "Value"],

            [
                "Age",
                str(
                    user_data.get(
                        "Age",
                        "N/A"
                    )
                )
            ],

            [
                "Gender",
                str(
                    user_data.get(
                        "Gender",
                        "N/A"
                    )
                )
            ],

            [
                "Degree",
                str(
                    user_data.get(
                        "Degree",
                        "N/A"
                    )
                )
            ],

            [
                "Branch",
                str(
                    user_data.get(
                        "Branch",
                        "N/A"
                    )
                )
            ],

            [
                "Semester",
                str(
                    user_data.get(
                        "Semester",
                        "N/A"
                    )
                )
            ],

            [
                "CGPA",
                str(
                    user_data.get(
                        "CGPA",
                        "N/A"
                    )
                )
            ]

        ]


        academic_table = Table(

            academic_data,

            colWidths=[
                180,
                300
            ]

        )


        academic_table.setStyle(
            TableStyle([

                (
                    "BACKGROUND",
                    (0, 0),
                    (-1, 0),
                    colors.HexColor(
                        "#5B3FD3"
                    )
                ),

                (
                    "TEXTCOLOR",
                    (0, 0),
                    (-1, 0),
                    colors.white
                ),

                (
                    "FONTNAME",
                    (0, 0),
                    (-1, 0),
                    "Helvetica-Bold"
                ),

                (
                    "GRID",
                    (0, 0),
                    (-1, -1),
                    0.5,
                    colors.HexColor(
                        "#CCCCCC"
                    )
                ),

                (
                    "ROWBACKGROUNDS",
                    (0, 1),
                    (-1, -1),
                    [
                        colors.white,
                        colors.HexColor(
                            "#F5F3FF"
                        )
                    ]
                ),

                (
                    "PADDING",
                    (0, 0),
                    (-1, -1),
                    8
                )

            ])
        )


        story.append(
            academic_table
        )


        story.append(
            Spacer(1, 15)
        )


        # ----------------------------------------------------
        # TECHNICAL SKILLS
        # ----------------------------------------------------

        story.append(
            Paragraph(
                "Technical & Professional Skills",
                heading_style
            )
        )


        skills_data = [

            ["Skill", "Level"],

            [
                "Python",
                str(
                    user_data.get(
                        "Python",
                        "N/A"
                    )
                )
            ],

            [
                "SQL",
                str(
                    user_data.get(
                        "SQL",
                        "N/A"
                    )
                )
            ],

            [
                "Java",
                str(
                    user_data.get(
                        "Java",
                        "N/A"
                    )
                )
            ],

            [
                "C++",
                str(
                    user_data.get(
                        "C++",
                        "N/A"
                    )
                )
            ],

            [
                "HTML / CSS",
                str(
                    user_data.get(
                        "HTML_CSS",
                        "N/A"
                    )
                )
            ],

            [
                "Machine Learning",
                str(
                    user_data.get(
                        "Machine_Learning",
                        "N/A"
                    )
                )
            ],

            [
                "Git / GitHub",
                str(
                    user_data.get(
                        "Git_GitHub",
                        "N/A"
                    )
                )
            ],

            [
                "Communication",
                str(
                    user_data.get(
                        "Communication",
                        "N/A"
                    )
                )
            ],

            [
                "English Communication",
                str(
                    user_data.get(
                        "English_Communication",
                        "N/A"
                    )
                )
            ],

            [
                "Problem Solving",
                str(
                    user_data.get(
                        "Problem_Solving",
                        "N/A"
                    )
                )
            ],

            [
                "Teamwork",
                str(
                    user_data.get(
                        "Teamwork",
                        "N/A"
                    )
                )
            ],

            [
                "Creativity",
                str(
                    user_data.get(
                        "Creativity",
                        "N/A"
                    )
                )
            ],

            [
                "Aptitude Level",
                str(
                    user_data.get(
                        "Aptitude_Level",
                        "N/A"
                    )
                )
            ]

        ]


        skills_table = Table(

            skills_data,

            colWidths=[
                250,
                230
            ]

        )


        skills_table.setStyle(
            TableStyle([

                (
                    "BACKGROUND",
                    (0, 0),
                    (-1, 0),
                    colors.HexColor(
                        "#5B3FD3"
                    )
                ),

                (
                    "TEXTCOLOR",
                    (0, 0),
                    (-1, 0),
                    colors.white
                ),

                (
                    "FONTNAME",
                    (0, 0),
                    (-1, 0),
                    "Helvetica-Bold"
                ),

                (
                    "GRID",
                    (0, 0),
                    (-1, -1),
                    0.5,
                    colors.HexColor(
                        "#CCCCCC"
                    )
                ),

                (
                    "ROWBACKGROUNDS",
                    (0, 1),
                    (-1, -1),
                    [
                        colors.white,
                        colors.HexColor(
                            "#F5F3FF"
                        )
                    ]
                ),

                (
                    "PADDING",
                    (0, 0),
                    (-1, -1),
                    7
                )

            ])
        )


        story.append(
            skills_table
        )


        story.append(
            Spacer(1, 15)
        )


        # ----------------------------------------------------
        # EXPERIENCE & INTERESTS
        # ----------------------------------------------------

        story.append(
            Paragraph(
                "Experience & Interests",
                heading_style
            )
        )


        internship_value = user_data.get(
            "Internship",
            ""
        )


        if str(
            internship_value
        ).lower() in [

            "1",
            "yes",
            "y",
            "true",
            "completed"

        ]:

            internship_display = (
                "Completed"
            )

        else:

            internship_display = (
                "Not Completed"
            )


        experience_data = [

            ["Field", "Value"],

            [
                "Interest",
                str(
                    user_data.get(
                        "Interest",
                        "N/A"
                    )
                )
            ],

            [
                "Projects",
                str(
                    user_data.get(
                        "Projects",
                        "N/A"
                    )
                )
            ],

            [
                "Internship",
                internship_display
            ],

            [
                "Certifications",
                str(
                    user_data.get(
                        "Certifications",
                        "N/A"
                    )
                )
            ]

        ]


        experience_table = Table(

            experience_data,

            colWidths=[
                180,
                300
            ]

        )


        experience_table.setStyle(
            TableStyle([

                (
                    "BACKGROUND",
                    (0, 0),
                    (-1, 0),
                    colors.HexColor(
                        "#5B3FD3"
                    )
                ),

                (
                    "TEXTCOLOR",
                    (0, 0),
                    (-1, 0),
                    colors.white
                ),

                (
                    "FONTNAME",
                    (0, 0),
                    (-1, 0),
                    "Helvetica-Bold"
                ),

                (
                    "GRID",
                    (0, 0),
                    (-1, -1),
                    0.5,
                    colors.HexColor(
                        "#CCCCCC"
                    )
                ),

                (
                    "ROWBACKGROUNDS",
                    (0, 1),
                    (-1, -1),
                    [
                        colors.white,
                        colors.HexColor(
                            "#F5F3FF"
                        )
                    ]
                ),

                (
                    "PADDING",
                    (0, 0),
                    (-1, -1),
                    8
                )

            ])
        )


        story.append(
            experience_table
        )


        story.append(
            Spacer(1, 20)
        )


        # ----------------------------------------------------
        # CAREER INSIGHT
        # ----------------------------------------------------

        story.append(
            Paragraph(
                "Career Insight",
                heading_style
            )
        )


        insight_text = (

            "CareerCompass AI analyzed your academic "
            "background, technical skills, interests, "
            "soft skills and practical experience to "
            "identify a suitable career direction. "
            "This recommendation is generated using "
            "the trained Machine Learning model and "
            "can be used as a starting point for "
            "exploring future career opportunities."

        )


        story.append(
            Paragraph(
                insight_text,
                normal_style
            )
        )


        story.append(
            Spacer(1, 25)
        )


        # ----------------------------------------------------
        # FOOTER
        # ----------------------------------------------------

        story.append(
            Paragraph(
                "Generated by CareerCompass AI",
                subtitle_style
            )
        )


        # ----------------------------------------------------
        # BUILD PDF
        # ----------------------------------------------------

        document.build(
            story
        )


        pdf_buffer.seek(0)


        # ----------------------------------------------------
        # SEND PDF
        # ----------------------------------------------------

        return send_file(

            pdf_buffer,

            as_attachment=True,

            download_name=(
                "CareerCompass_AI_Report.pdf"
            ),

            mimetype="application/pdf"

        )


    except Exception as e:

        print("=" * 60)
        print("REPORT GENERATION ERROR")
        print("=" * 60)
        print(str(e))
        print("=" * 60)


        return (
            "Could not generate report: "
            + str(e)
        )


# ============================================================
# RUN APPLICATION
# ============================================================

if __name__ == "__main__":

    print()

    print("=" * 60)

    print(
        "             CAREERCOMPASS AI"
    )

    print(
        "             FLASK APPLICATION"
    )

    print("=" * 60)

    print()

    print(
        "Open this URL in your browser:"
    )

    print()

    print(
        "http://127.0.0.1:5000"
    )

    print()

    print("=" * 60)


    app.run(

        host="127.0.0.1",

        port=5000,

        debug=True

    )