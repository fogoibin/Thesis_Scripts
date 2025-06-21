import config_data
from openai import OpenAI

CHAT_MODEL = "gpt-4.1-nano"
VECTOR_STORE_IDS = ["vs_682b496f5bf88191bdbefc9d749e0562"]
MAX_RESULTS = 5
BASE_PROMPT = "As an expert QA bot, your role is to offer precise, accurate responses. Ensure your answer to the following question is both informative and to the point."
MAX_OUTPUT_TOKENS = 300

openai_key = config_data.get_openai_key()
client = OpenAI(api_key=openai_key)


def build_prompt(question):
    return f"{BASE_PROMPT}\n\nQuestion: {question}"



def answer_question(question):
    response = client.responses.create(
        model=CHAT_MODEL,
        tools=[{
            "type": "file_search",
            "vector_store_ids": VECTOR_STORE_IDS,
            "max_num_results": MAX_RESULTS
        }],
        input=build_prompt(question),
        max_output_tokens=MAX_OUTPUT_TOKENS,
        tool_choice="required"
    )


    # answer_text = response.output[1].content[0].text
    # citation_files = response.output[1].content[0].annotations[0].filename

    answer_text = ""
    citation_files = []
    for item in getattr(response, "output", []):
        if getattr(item, "type", "") == "message":
            for part in getattr(item, "content", []):
                if getattr(part, "type", "") == "output_text":
                    answer_text += part.text
                    for ann in getattr(part, "annotations", []):
                        fname = getattr(ann, "filename", None)
                        if fname and fname not in citation_files:
                            citation_files.append(fname)

    # print(response)
    return answer_text, citation_files




if __name__ == "__main__":
    # user_query = input("Ask: ")
    user_query = "What happens to you if you eat watermelon seeds?"
    print(f"Question: {user_query}")
    answer, sources = answer_question(user_query)
    print(f"Answer: {answer}")
    print(f"Sources: {sources}")
