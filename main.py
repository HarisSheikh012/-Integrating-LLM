
import os
import json

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv
from groq import Groq

# Load environment variables
load_dotenv()

# Connect to Groq
client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)

# Create FastAPI application
app = FastAPI(
    title="AI Support Ticket Summarizer",
    description="An AI-powered support ticket analysis API",
    version="1.0"
)


# Define the incoming ticket structure
class TicketRequest(BaseModel):
    customer_name: str
    order_id: str
    message: str


# Create API endpoint
@app.post("/api/v1/tickets/summarize")
def summarize_ticket(ticket: TicketRequest):

    try:
        response = client.chat.completions.create(
            model="openai/gpt-oss-20b",

            messages=[
                {
                    "role": "system",
                    "content": """
                    You are an AI customer support analyst.

                    Analyze the customer's support ticket.

                    Return a JSON object with these fields:
                    {
                        "summary": "Short summary of the issue",
                        "category": "delivery, payment, refund or other",
                        "priority": "low, medium, high or urgent",
                        "recommended_action": "What support should do next"
                    }

                    Return valid JSON only.
                    Do not invent order information.
                    """
                },
                {
                    "role": "user",
                    "content": f"""
                    Customer: {ticket.customer_name}
                    Order ID: {ticket.order_id}
                    Issue: {ticket.message}
                    """
                }
            ],

            response_format={"type": "json_object"}
        )

        # Extract the AI response
        ai_response = response.choices[0].message.content

        # Convert JSON text into Python dictionary
        result = json.loads(ai_response)

        return {
            "success": True,
            "customer_name": ticket.customer_name,
            "order_id": ticket.order_id,
            "ai_analysis": result
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"AI processing failed: {str(e)}"
        )
