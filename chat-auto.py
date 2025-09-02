import os, atexit

from app.modules.chat.services  import get_chat_service
from app.ai.chain_types         import ChainType
from app.ai.chat_response       import ChatResponse

chatService         = get_chat_service()

def outputResult( response : ChatResponse ):
    print(f"\n---\nQuestion: {response.question}")
    print(f"Answer: {response.answer}\n---")

# Chat service
chatService \
    .setChainType(ChainType.Stuff) \
    .setTemperature(0.1) \
    .setMaxTokens(500) \
    .setSystemPrompt("You are an HR assistant to help new employees understand the company") \
    .setResultCount(2)

outputResult( chatService.ask("what value is placed on training?") )
outputResult( chatService.ask("what is the company culture like?") )

chatService.setChainType(ChainType.MapReduce)
outputResult( chatService.ask("what value is placed on training?") )
outputResult( chatService.ask("what is the company culture like?") )

chatService.setChainType(ChainType.Refine)
outputResult( chatService.ask("what value is placed on training?") )
outputResult( chatService.ask("what is the company culture like?") )

atexit.register(chatService.close)
