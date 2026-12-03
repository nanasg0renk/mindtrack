import gradio as gr
import pandas as pd
import joblib

# Load model
model = joblib.load("decision_tree_model.joblib")
scaler = joblib.load("scaler.joblib")
label_encoder = joblib.load("label_encoder.joblib")


def predict(
    study_hours,
    sleep_schedules,
    class_attendance,
    sleep_quality,
    stress_levels,
    social_media_activity,
    club_event_participation
):

    data = pd.DataFrame([[
        study_hours,
        sleep_schedules,
        class_attendance,
        sleep_quality,
        stress_levels,
        social_media_activity,
        club_event_participation
    ]], columns=[
        "Study_Hours",
        "Sleep_Schedules",
        "Class_Attendance",
        "Sleep_Quality",
        "Stress_Levels",
        "Social_Media_Activity",
        "Club_Event_Participation"
    ])

    scaled = scaler.transform(data)

    prediction = model.predict(scaled)

    result = label_encoder.inverse_transform(prediction)

    risk = result[0]

    if str(risk).lower() == "low":
        return "🟢 LOW RISK"

    elif str(risk).lower() == "medium":
        return "🟡 MEDIUM RISK"

    elif str(risk).lower() == "high":
        return "🔴 HIGH RISK"

    else:
        return f"Prediction Result: {risk}"


demo = gr.Interface(
    fn=predict,
    inputs=[
        gr.Number(label="📚 Study Hours", value=4.2),
        gr.Number(label="😴 Sleep Schedules", value=4.8),
        gr.Number(label="🏫 Class Attendance (%)", value=63.9),
        gr.Number(label="🛌 Sleep Quality", value=4.0),
        gr.Number(label="😰 Stress Levels", value=42.6),
        gr.Number(label="📱 Social Media Activity", value=0.1),
        gr.Number(label="🎭 Club Event Participation", value=9.0),
    ],
    outputs=gr.Textbox(label="🧠 Mental Health Prediction"),
    title="🧠 MINDTRACK",
    description="""
    AI-Based Student Mental Health Risk Prediction

    Enter student activity data below.
    The AI model will predict the student's Mental Health Risk level.
    """
)

demo.launch(
    server_name="0.0.0.0",
    server_port=7860
)
