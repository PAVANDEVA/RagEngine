from fastapi import APIRouter
from pydantic import BaseModel
from app.service.chat import answers;

router = APIRouter()

class ChatRequest(BaseModel):
    user_input: str

@router.post("/chat")
async def get_chat_response(chat_request: ChatRequest):
    user_input = chat_request.user_input
    # Here you would typically process the user input and generate a response
    return await answers(user_input)
      