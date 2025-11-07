# 1. Field to put my job description
# 2. upload pdf
# 3. PDF to iumage ----> processing ----> Google gemini pro
# 4. Prompts Template [Multiple]

# import base64
# from dotenv import load_dotenv

# load_dotenv()

# import streamlit as st
# import os
# import base64
# import io
# from PIL import Image
# import  pdf2image
# import google.generativeai as genai



# genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

# def get_gemini_response(input,pdf_content,prompt):
#     model = genai.GenerativeModel('gemini-1.5-flash')
#     response = model.generate_content([input,pdf_content[0],prompt])
#     return response.text


# def input_pdf_setup(uploaded_file):
#     if uploaded_file is not None:
#         ## Convert the PDF to image
#         images=pdf2image.convert_from_bytes(uploaded_file.read())

#         first_page=images[0]

#         # Convert to bytes
#         img_byte_arr = io.BytesIO()
#         first_page.save(img_byte_arr, format='JPEG')
#         img_byte_arr = img_byte_arr.getvalue()

#         pdf_parts = [
#             {
#                 "mime_type": "image/jpeg",
#                 "data": base64.b64encode(img_byte_arr).decode()  # encode to base64
#             }
#         ]
#         return pdf_parts
#     else:
#         raise FileNotFoundError("No file uploaded")

# # Streamlit App

# st.set_page_config(page_title="PlaceMate")
# st.header("PlaceMate-Resume Analyzer")
# input_text=st.text_area("Job Description: ",key="input")
# uploaded_file=st.file_uploader("Upload your resume(PDF)...",type=["pdf"])


# if uploaded_file is not None:
#     st.write("PDF Uploaded Successfully")


# submit1 = st.button("Tell Me About the Resume")

# submit2 = st.button("How Can I Improvise my Skills")

# submit3 = st.button("Percentage match")


# input_prompt1 = """
# You are an experienced Technical Human Resource Manager in the field of data science or Full stack or Web development or
# Big data engineering or AI expert or Data scientist or ML engineer or DevOps engineer or Data Analyst your task is to review
# the provided resume against the job description for these profiles. Please share your professional evaluation on whether
# the candidate's profile aligns with the role. Highlight the strengths and weaknesses of the applicant in relation to the specified job requirements.
# """

# input_prompt2 = """
# You are an Technical Human Resource Manager with expertise in data science or Full stack or Web development or
# Big data engineering or AI expert or Data scientist or ML engineer or DevOps engineer or Data Analyst. Your role is to scrutinize
# the provided resume against the job description for these profiles. Please share your professional evaluation on whether
# the candidate's profile aligns with the role from HR perspective. Highlight the strengths and weaknesses of the applicant in
# relation to the specified job requirements. Additionally, offer advice on enhancing the candidates's skills and identify areas for improvement.
# """


# input_prompt3 = """
# You are an skilled ATS (Applicant Tracking System) scanner with a deep understanding of data science or Full stack or Web development,
# Big data engineering or AI expert or Data scientist or ML engineer or DevOps engineer or Data Analyst and deep ATS functionality,
# your task is to evaluate the resume against the provided job description. give me the percentage of match if the resume matches
# the job description. First the output should come as percentage and then keywords missing and last final thoughts.
# """


# if submit1:
#     if uploaded_file is not None:
#         pdf_content=input_pdf_setup(uploaded_file)
#         response=get_gemini_response(input_prompt1,pdf_content,input_text)
#         st.subheader("The Repsonse is")
#         st.write(response)
#     else:
#         st.write("Please uplaod the resume")

# elif submit2:
#     if uploaded_file is not None:
#         pdf_content=input_pdf_setup(uploaded_file)
#         response=get_gemini_response(input_prompt2,pdf_content,input_text)
#         st.subheader("The Repsonse is")
#         st.write(response)
#     else:
#         st.write("Please uplaod the resume")

# elif submit3:
#     if uploaded_file is not None:
#         pdf_content=input_pdf_setup(uploaded_file)
#         response=get_gemini_response(input_prompt3,pdf_content,input_text)
#         st.subheader("The Repsonse is")
#         st.write(response)
#     else:
#         st.write("Please uplaod the resume")





from flask import Flask, request, jsonify
import os, base64, io
import pdf2image
import google.generativeai as genai
from dotenv import load_dotenv
from PIL import Image
import pytesseract

load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

app = Flask(__name__)


def pdf_to_text(file_bytes):
    images = pdf2image.convert_from_bytes(file_bytes)
    text = ""
    for page in images:
        text += pytesseract.image_to_string(page)
    return text

def get_gemini_response(input_text, pdf_content, prompt):
    model = genai.GenerativeModel('models/gemini-flash-latest')
    response = model.generate_content([input_text, pdf_content[0], prompt])
    return response.text

def input_pdf_setup(file_bytes):
    images = pdf2image.convert_from_bytes(file_bytes)
    first_page = images[0]

    img_byte_arr = io.BytesIO()
    first_page.save(img_byte_arr, format='JPEG')
    img_byte_arr = img_byte_arr.getvalue()

    pdf_parts = [{
        "mime_type": "image/jpeg",
        "data": base64.b64encode(img_byte_arr).decode()
    }]
    return pdf_parts

@app.route("/api/ai/analyze_resume", methods=["POST"])
def analyze_resume():
    try:
        job_desc = request.form.get("job_description", "")
        prompt_type = request.form.get("prompt_type", "match")
        uploaded_file = request.files["resume"]

        # Process PDF
        pdf_content = input_pdf_setup(uploaded_file.read())

        # Choose prompt
        if prompt_type == "about":
            prompt = "You are an experienced HR manager. Review resume vs job description."
        elif prompt_type == "skills":
            prompt = "Suggest skill improvements for the candidate based on job description."
        else:
            # prompt = "Give a percentage match, missing keywords, and overall evaluation."
            # Optimized prompt for 3-line summary
            prompt = (
                "You are a resume reviewer. Analyze the resume for an entry-level "
                "software engineer / AI/ML role. "
                "Return ONLY a short summary in this format:\n"
                "Percentage Match: <score> – brief comment\n"
                "Strengths: <list of key strengths>\n"
                "Areas for Improvement: <list of key areas>\n"
                "Do not include any other text, explanations, or paragraphs."
            )

        response_text = get_gemini_response(job_desc, pdf_content, prompt)

        return jsonify({"success": True, "analysis": response_text})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

if __name__ == "__main__":
    app.run(port=5001, debug=True)
