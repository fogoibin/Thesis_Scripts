import config_data
from openai import OpenAI
from pinecone import Pinecone
from openai.types.chat import ChatCompletionSystemMessageParam, ChatCompletionUserMessageParam

EMBED_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4.1-nano"
INDEX_NAME = "wikipedia-vital-articles-level1"
NAMESPACE = "__default__"
BASE_PROMPT = "As an expert QA bot, your role is to offer precise, accurate responses. Ensure your answer to the following question is both informative and to the point."
FALLBACK_MESSAGE = "I couldn't find reliable context information for your question in my knowledge base. I'll answer based on my broader knowledge instead."
SIMILARITY_THRESHOLD = 0.


openai_key = config_data.get_openai_key()
pinecone_key = config_data.get_pinecone_key()

openai_client = OpenAI(api_key=openai_key)
pinecone_client = Pinecone(api_key=pinecone_key, environment="us-east-1-aws")
index = pinecone_client.Index(INDEX_NAME)


def generate_embedding(text):
    return openai_client.embeddings.create(model=EMBED_MODEL, input=[text]).data[0].embedding


def fetch_relevant_context(embedding, top_k=2):
    res = index.query(
        vector=embedding,
        top_k=top_k,
        NAMESPACE="__default__",
        include_metadata=True
    )

    parts = [
        f"Title: {m.metadata['title']}\n{m.metadata['text']}"
        for m in res.matches
    ]
    sources = [m.metadata['title'] for m in res.matches]
    sim_scores = [mat.score for mat in res.matches]

    return "\n\n".join(parts), sources, sim_scores


def answer_question(question):
    emb = generate_embedding(question)
    context, sources, sim_scores  = fetch_relevant_context(emb)

    # Use fallback if 1st similarity score is below threshold
    if sim_scores[0] < SIMILARITY_THRESHOLD:
        context = FALLBACK_MESSAGE

    response = openai_client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": BASE_PROMPT},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}
        ],
        max_tokens=100
    )
    text = response.choices[0].message.content
    return text, sources, sim_scores


if __name__ == "__main__":
    # user_query = input("Ask: ")
    user_query = "What happens to you if you eat watermelon seeds?"
    print(f"Question: {user_query}")
    answer, sources, sim_scores = answer_question(user_query)
    print(f"Answer: {answer}")
    print(f"Sources: {sources}")
    print(f"Similarity Scores: {sim_scores}")
