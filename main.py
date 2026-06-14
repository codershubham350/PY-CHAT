from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import MessagesPlaceholder,ChatPromptTemplate, HumanMessagePromptTemplate
from langchain_classic.memory import ConversationBufferMemory, ConversationSummaryMemory
# from langchain_community.chat_message_histories import FileChatMessageHistory
from dotenv import load_dotenv
from langchain_classic.globals import set_debug

set_debug(True)

chat = ChatOpenAI()

load_dotenv()

chat = ChatOpenAI()

# memory = ConversationBufferMemory(
#     chat_memory = FileChatMessageHistory(file_path="messages.json"),
#     memory_key="messages", 
#     return_messages=True)

memory = ConversationSummaryMemory(
    memory_key="messages", 
    return_messages=True,
    llm=chat
    )

prompt = ChatPromptTemplate(
    input_variables=["content", "messages"],
    messages = [
        MessagesPlaceholder(variable_name="messages"),
        HumanMessagePromptTemplate.from_template("{content}")
    ]
)

parser = StrOutputParser()

chain = prompt | chat | parser

while True:
    content = input(">>")

    memory_variables = memory.load_memory_variables({})

    result  = chain.invoke({
        "content": content,
        "messages": memory_variables["messages"]
        })
    
    memory.save_context(
        {"input": content }, 
        {"output": result}
        )
    print(result)