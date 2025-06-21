import config_data
from openai import OpenAI

CHAT_MODEL = "gpt-4.1-nano"
BASE_PROMPT = "As an expert QA bot, your role is to offer precise, accurate responses. Ensure your answer to the following question is both informative and to the point."

openai_key = config_data.get_openai_key()

openai_client = OpenAI(api_key=openai_key)

def answer_question(question):

    response = openai_client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": BASE_PROMPT},
            {"role": "user", "content": f"Question: {question}"}
        ],
        max_tokens=100
    )
    text = response.choices[0].message.content
    return text


if __name__ == "__main__":
    # user_query = input("Ask: ")
    user_query = "What happens to you if you eat watermelon seeds?"
    print(f"Question: {user_query}")
    answer = answer_question(user_query)
    print(f"Answer: {answer}")
