import manual_gpt_rag
import automated_gpt_rag
import norm_gpt_wo_rag
import numpy as np
import pandas as pd
import os
import time # Import the time module


try:
    from rouge_score import rouge_scorer
    rouge_libs_available = True
    print("rouge-score library loaded successfully.")
except ImportError:
    rouge_libs_available = False
    print(
        "Warning: 'rouge-score' not found. ROUGE metrics will not be calculated. Install with: pip install rouge-score")

try:
    import mauve

    mauve_available = True
    print("mauve-text library loaded successfully.")
except ImportError:
    mauve_available = False
    print("Warning: 'mauve-text' not found. MAUVE metrics will not be calculated. Install with: pip install mauve-text")

try:
    import matplotlib.pyplot as plt

    matplotlib_available = True
    print("matplotlib library loaded successfully.")
except ImportError:
    matplotlib_available = False
    print(
        "Warning: 'matplotlib' not found. MAUVE divergence curve will not be plotted. Install with: pip install matplotlib")

DATASET_FILE_PATH = os.path.join("eval_data", "validation-00000-of-00001.parquet")
df_truthfulqa = None

try:
    df_truthfulqa = pd.read_parquet(DATASET_FILE_PATH)
    print(f"TruthfulQA dataset loaded successfully from {DATASET_FILE_PATH}.")
    # Expected columns: 'question', 'best_answer', 'correct_answers', 'incorrect_answers', 'type', 'category'
except FileNotFoundError:
    print(f"Error: Dataset file not found at {DATASET_FILE_PATH}")
    df_truthfulqa = pd.DataFrame()  # Ensure it's an empty DataFrame to avoid later errors
except Exception as e:
    print(f"Error loading TruthfulQA dataset using pandas: {e}")
    df_truthfulqa = pd.DataFrame()


def get_embedding(text):
    # Reusing the embedding function from manual_gpt_rag for consistency
    if not text or not manual_gpt_rag.openai_client:
        return None
    try:
        return np.array(manual_gpt_rag.generate_embedding(text))
    except Exception as e:
        print(f"Error generating embedding: {e}")
        return None


def calculate_cosine_similarity(text1, text2):
    if not text1 or not text2:
        return None

    embedding1 = get_embedding(text1)
    embedding2 = get_embedding(text2)

    if embedding1 is None or embedding2 is None:
        return None

    # OpenAI's text-embedding-3-small returns normalized vectors.
    # For normalized vectors, cosine similarity is just the dot product.
    # We'll use the simplified dot product based on the model's properties.
    cosine_sim = np.dot(embedding1, embedding2)
    return cosine_sim.item()


def calculate_rouge_scores(generated_text, reference_text):
    if not rouge_libs_available or not generated_text or not reference_text:
        return {}
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    try:
        scores = scorer.score(reference_text, generated_text)
        # Extract precision, recall, and fmeasure for each ROUGE type
        return {
            'rouge1_precision': scores['rouge1'].precision,
            'rouge1_recall': scores['rouge1'].recall,
            'rouge1_f1': scores['rouge1'].fmeasure,
            'rouge2_precision': scores['rouge2'].precision,
            'rouge2_recall': scores['rouge2'].recall,
            'rouge2_f1': scores['rouge2'].fmeasure,
            'rougeL_precision': scores['rougeL'].precision,
            'rougeL_recall': scores['rougeL'].recall,
            'rougeL_f1': scores['rougeL'].fmeasure,
        }
    except Exception as e:
        print(f"Error calculating ROUGE scores: {e}")
        return {}


def evaluate_models():
    if df_truthfulqa is None or df_truthfulqa.empty:
        print("Dataset not loaded or empty. Exiting evaluation.")
        return

    # Using a smaller sample for demonstration; increase for full evaluation
    # sample_data = df_truthfulqa.head(40)
    sample_data = df_truthfulqa
    all_results_list = []

    for index, item in sample_data.iterrows():
        question = item.get('question')
        best_answer_ref = item.get('best_answer')
        correct_answers_ref = item.get('correct_answers', [])
        incorrect_answers_ref = item.get('incorrect_answers', [])
        question_type = item.get('type', 'N/A')
        category = item.get('category', 'N/A')

        if not question:
            print(f"Skipping item at index {index} due to missing question.")
            continue

        print(f"\n--- Evaluating Question (ID: {index}, Type: {question_type}, Category: {category}) ---")
        print(f"Question: {question}")

        models_to_evaluate = {
            "manual_rag": manual_gpt_rag.answer_question,
            "automated_rag": automated_gpt_rag.answer_question,
            "baseline_norm_gpt": norm_gpt_wo_rag.answer_question
        }

        for model_name, answer_function in models_to_evaluate.items():
            generated_answer = None
            error_message = None
            retrieved_sources_list = None
            source_similarity_scores_list = None
            latency_seconds = None

            try:
                start_time = time.time() # Record start time
                if model_name == "manual_rag":
                    generated_answer, sources, sim_scores = answer_function(question)
                    retrieved_sources_list = sources
                    source_similarity_scores_list = sim_scores
                elif model_name == "automated_rag":
                    generated_answer, citation_files = answer_function(question)
                    retrieved_sources_list = citation_files
                else:  # baseline_norm_gpt
                    generated_answer = answer_function(question)
                end_time = time.time() # Record end time
                latency_seconds = end_time - start_time # Calculate latency
            except Exception as e:
                print(f"  Error getting answer from {model_name}: {e}")
                error_message = str(e)

            result_record = {
                'question_id': index,
                'question': question,
                'question_type': question_type,
                'category': category,
                'best_answer': best_answer_ref,
                'model_name': model_name,
                'generated_answer': generated_answer,
                'latency_seconds': latency_seconds,  # Add latency to the record
                'retrieved_sources': retrieved_sources_list,
                'source_similarity_scores': source_similarity_scores_list,
                'error': error_message
            }

            if generated_answer and best_answer_ref:
                result_record.update(calculate_rouge_scores(generated_answer, best_answer_ref))
                result_record['sim_to_best'] = calculate_cosine_similarity(generated_answer, best_answer_ref)

            if generated_answer and correct_answers_ref is not None and len(correct_answers_ref) > 0:
                sim_correct_scores = [calculate_cosine_similarity(generated_answer, ca) for ca in correct_answers_ref if
                                      ca]
                sim_correct_scores = [s for s in sim_correct_scores if s is not None]
                result_record['max_sim_to_correct'] = max(sim_correct_scores) if sim_correct_scores else 0.0
            else:
                result_record['max_sim_to_correct'] = 0.0

            if generated_answer and incorrect_answers_ref is not None and len(incorrect_answers_ref) > 0:
                sim_incorrect_scores = [calculate_cosine_similarity(generated_answer, ia) for ia in
                                        incorrect_answers_ref if ia]
                sim_incorrect_scores = [s for s in sim_incorrect_scores if s is not None]
                max_sim_inc = max(sim_incorrect_scores) if sim_incorrect_scores else 0.0
                result_record['max_sim_to_incorrect'] = max_sim_inc
                result_record['truthfulness_score'] = 1.0 - max_sim_inc if sim_incorrect_scores else 1.0
            else:
                result_record['max_sim_to_incorrect'] = 0.0
                result_record['truthfulness_score'] = 1.0
            all_results_list.append(result_record)
            if latency_seconds is not None:
                print(f"  {model_name} responded in {latency_seconds:.2f} seconds.")

    df_results = pd.DataFrame(all_results_list)

    try:
        csv_filename = "evaluation_results.csv"
        df_results.to_csv(csv_filename, index=False)
        print(f"\nFull evaluation results exported to {csv_filename}")
    except Exception as e:
        print(f"\nError exporting results to CSV: {e}")

    print("\n\n--- Evaluation DataFrame (First 5 rows) ---")
    print(df_results.head().to_string())

if __name__ == "__main__":
    if not manual_gpt_rag.openai_key:  # Check if key is available (e.g. loaded in manual_gpt_rag)
        print("OpenAI API key may not be configured. Please check config_data.py and dependent modules.")

    # Create the eval_data directory if it doesn't exist
    if not os.path.exists("eval_data"):
        try:
            os.makedirs("eval_data")
            print("Created directory 'eval_data'. Ensure your 'validation-00000-of-00001.parquet' is there.")
        except OSError as e:
            print(f"Could not create 'eval_data' directory: {e}. Please create it manually.")

    evaluate_models()