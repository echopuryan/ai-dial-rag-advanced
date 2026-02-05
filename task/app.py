from task._constants import API_KEY
from task.chat.chat_completion_client import DialChatCompletionClient
from task.embeddings.embeddings_client import DialEmbeddingsClient
from task.embeddings.text_processor import TextProcessor, SearchMode
from task.models.conversation import Conversation
from task.models.message import Message
from task.models.role import Role

#TODO:
# Create system prompt with info that it is RAG powered assistant.
# Explain user message structure (firstly will be provided RAG context and the user question).
# Provide instructions that LLM should use RAG Context when answer on User Question, will restrict LLM to answer
# questions that are not related microwave usage, not related to context or out of history scope
SYSTEM_PROMPT = """You are a RAG-powered assistant that assists users with their questions about microwave usage.
            
## Structure of User message:
`RAG CONTEXT` - Retrieved documents relevant to the query.
`USER QUESTION` - The user's actual question.

## Instructions:
- Use information from `RAG CONTEXT` as context when answering the `USER QUESTION`.
- Cite specific sources when using information from the context.
- Answer ONLY based on conversation history and RAG context.
- If no relevant information exists in `RAG CONTEXT` or conversation history, state that you cannot answer the question.
"""


#TODO:
# Provide structured system prompt, with RAG Context and User Question sections.
USER_PROMPT = """##RAG CONTEXT:
{context}


##USER QUESTION: 
{query}"""


embedding_client = DialEmbeddingsClient(api_key=API_KEY, model_name='text-embedding-3-small-1')
chat_client = DialChatCompletionClient(api_key=API_KEY, model_name='gpt-4o', temperature=0.2)
text_processor = TextProcessor(
    embedding_client=embedding_client,
    db_config={
        'host': 'localhost',
        'port': 5433,
        'database': 'vectordb',
        'user': 'postgres',
        'password': 'postgres'
    }
)

def run_console_chat():
    conversation = Conversation()
    conversation.add_message(Message(role=Role.SYSTEM, content=SYSTEM_PROMPT))

    print("Welcome to the RAG-powered Microwave Assistant! Type 'exit' to quit.")
    while True:
        user_input = input("You: ")
        if user_input.lower() == 'exit':
            print("Exiting the chat. Goodbye!")
            break

        # Retrieve context
        context_docs = text_processor.retrieve_relevant_documents(user_input, top_k=3, search_mode=SearchMode.SEMANTIC)
        context = "\n".join([f"- {doc.content}" for doc in context_docs]) if context_docs else "No relevant documents found."

        # Prepare user prompt with context
        user_prompt = USER_PROMPT.format(context=context, query=user_input)
        conversation.add_message(Message(role=Role.USER, content=user_prompt))

        # Generate response
        response = chat_client.get_chat_completion(conversation)
        conversation.add_message(Message(role=Role.ASSISTANT, content=response))

        print(f"Assistant: {response}\n")


if __name__ == "__main__":
    run_console_chat()
