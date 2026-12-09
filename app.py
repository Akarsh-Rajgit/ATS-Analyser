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
