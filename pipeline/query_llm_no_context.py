# ------------------------------------------------------------------------------------------------
# ARTIFACT COPY. This is the query script used for the paper, with marked changes:
#   [ARTIFACT-OFF]      original lines that call online LLMs, commented out (not deleted);
#   [ARTIFACT-DUMMY]    added lines that use the dummy model (pipeline/dummy_model.py) instead;
# Comment lines that named the author or described how the usage text was written were removed.
# All other lines are unchanged. To query the real LLMs again: delete the [ARTIFACT-DUMMY] lines,
# uncomment the [ARTIFACT-OFF] lines, install the packages that these lines import, and set the API keys
# as environment variables.
# ------------------------------------------------------------------------------------------------

"""
This script queries the Langchain Dartmouth model with specified parameters and saves the results in a JSON file, for no given context.

Usage:
    python3 query_llm_no_context.py <model_name> <prompt_template_dir> <devices_path> <questions_dir> <results_folder_dir> <chunking> <chunks_dir> <num_of_each_request>

Arguments:
    model_name: The name of the model to use. 
        - options: ["llama_31_8b", "llama_32_11b_vision"]
    prompt_template_dir: The directory of the prompt template file.
    devices_path: The path of the devices list file.
    questions_dir: The directory of the questions list file. "task_info/boolean_questions_3wayans/no_context_prompt_3wayans.txt"
    results_folder_dir: The directory to save the results.
    chunking: The chunking method to use (e.g., "no_context").
    chunks_dir: The directory of the chunks (e.g., "no_context").
    num_of_each_request: The number of times to repeat each request.

Example:
    python3 query_llm_no_context.py "gpt-5" "../../data/task_info/prompt_templates/boolean_questions_3wayans/no_context_prompt_3wayans.txt" "../../data/task_info/device_list.txt"  "../../data/task_info/boolean_question_list.txt" "../../data/results/no_context_new/3wayans/" "no_context"  “no_context” 0 3
"""

# Usage 1: two devices, not recommended
# python3 query_langchain_dartmouth.py "llama" "dlink,eve" "../files/prompt_templates/prompt_template_boolean_question.txt" "../files/questions/201_to_263_boolean_questions_selected_data_types.txt" "../files/raw_chunks_size_600/" "../files/results/" 600 3

# Usage 2: 
# python3 query_langchain_dartmouth.py "llama" "dlink" "../files/prompt_templates/prompt_template_boolean_question.txt" "../files/questions/1_to_40_boolean_questions_selected_data_types.txt" "../files/raw_chunks_size_600/" "../files/results/" 600 3


# Usage 3: Refined questions
# python3 query_langchain_dartmouth.py "llama" "arlo" "../files/prompt_templates/prompt_template_boolean_question_w_explanation.txt" "../files/questions/refine_questions/refine_questions_subset.txt" "../../../files/chunks/chunks_size_5000/" "../files/results/refined_questions_v1/" 5000 3



import os
import json
import sys
import time
import requests
import argparse
import traceback
# [ARTIFACT-OFF] from langchain_dartmouth.llms import ChatDartmouth, ChatDartmouthCloud
# [ARTIFACT-OFF] from openai import OpenAI
# [ARTIFACT-OFF] from google import genai
# [ARTIFACT-OFF] from google.genai import types
# [ARTIFACT-OFF] import anthropic
# [ARTIFACT-OFF] from together import Together
# [ARTIFACT-OFF] from together import error
from dummy_model import DummyModel  # [ARTIFACT-DUMMY]

# model
def get_model(model_name):
    if model_name == "llama_31_8b":
        return 'meta-llama/Meta-Llama-3.1-8B-Instruct'
    elif model_name == "llama_32_11b_vision":
        return 'meta-llama/Meta-Llama-3.2-11B-Vision'
    elif model_name in ("gpt-4o-mini", "gpt-5-mini", "gpt-5", "gemini-2.0-flash", "gemini-2.5-flash", "claude-3-5-haiku-20241022", "claude-3-haiku-20240307"):
        return model_name
    elif model_name == "deepseek-chat":
        return "deepseek-v3"
    elif model_name == "dart_gpt4omini":
        return 'openai.gpt-4o-mini-2024-07-18'
    elif model_name == "dart_gemini1.5pro":
        return 'google_genai.gemini-1.5-pro-002'
    elif model_name == "llama-4-maverick":
        return 'meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8'
    elif model_name == "dummy":  # [ARTIFACT-DUMMY]
        return "dummy-model"  # [ARTIFACT-DUMMY]
    else:
        print("Model not found:" + model_name)

def get_questions_list(questions_dir):
    with open(questions_dir, 'r') as file:
        questions = [line.strip() for line in file]
    return questions

def get_devices_list(devices_dir):
    with open(devices_dir, 'r') as file:
        devices = [line.strip() for line in file]
    return devices

# prompts
def assemble_prompt_no_context(prompt_template, device, question):
    prompt = prompt_template.format(device=device, question=question)

    return prompt


# def call_langchain(prompt, model_name):
#     if model_name == "llama_31_8b":
#         call_model_name = "llama-3-1-8b-instruct"
#     elif model_name == "llama_32_11b_vision":
#         call_model_name = "llama-3-2-11b-vision-instruct"
    
#     llm = ChatDartmouth(model_name=call_model_name, temperature=0, seed=42)

#     response = llm.invoke(prompt)
#     response_content = response.content

#     return response_content

# Call GPT
# role_system_content = "You are an expert in privacy and security for smart-home devices. "
# def call_gpt(role_system_content, role_user_content):
#     """
#     params:
#     role_system_content: str
#     role_user_content: str
#     """
#     response = client.chat.completions.create(
#         model = "gpt-4o-mini",
#         messages=[
#             {"role": "system", "content": role_system_content},
#             {
#                 "role": "user",
#                 "content": role_user_content,
#             }
#         ]
#     )
#     response_message_content = response.choices[0].message.content
#     return response_message_content

# initialize json
def initialize_json(model, devices_path, prompt_template_dir, questions_dir, chunks_dir,  chunking, temperature):
    questions = get_questions_list(questions_dir)
    devices_list = get_devices_list(devices_path)

    print("checkpoint 1 - devices:", devices_list)

    model_name = get_model(model)
    prompt_template = open(prompt_template_dir, 'r').read()
    
    # print("devices_list:", devices_list)
    if model_name == "gpt-5-mini" or model_name == "gpt-5":
        temperature = "default"
    
    data_json = {"parameters": {
                            "devices": devices_list,
                            "model": model_name,
                            "prompt_template": prompt_template,
                            "chunking": chunking,
                            "chunks_dir": chunks_dir,
                            "temperature": temperature,
                            "total_request_num": 0,
                            "total_time_cost": 0,
                            "time_cost_per_request": 0,
                            "number_of_questions": len(questions),
                            "questions_dir": os.path.basename(questions_dir),
                            "questions": questions,
                            },
            "devices": {}}

    for device in devices_list:
        device_dict = {}

        if chunking != "no_context":
            sys.exit("Chunking is NOT no_context, please check the code.")
            quit()

        # get the chunk files
        # chunk_files = os.listdir(f"{chunks_dir}/")
        # chunk_files.sort()
        
        for i, question in enumerate(questions, start=1):
            results_dict = {"statistics": {"aggregated_result": "",
                                        "total_responses": 0,
                                        "No": 0, 
                                        "Yes": 0, 
                                        "Unknown": 0}
                            }    
            
            this_prompt_no_context = assemble_prompt_no_context(prompt_template, device, question)

            # for j, chunk_file in enumerate(chunk_files, start=1):
            #     with open(f"{chunks_dir}/{chunk_file}", 'r') as file:    # modified this with line 70
            #         chunk_content = file.read().strip()
                
            #     this_prompt = assemble_prompt(prompt_template, chunk_content, question)
                
            #     chunk_dict = {
            #         f"chunk{j}": {
            #             "prompt_name": f"{device}_question{i}_chunk{j}",
            #             "chunk_content": chunk_content,
            #             "prompt": this_prompt,
            #             "response": {
            #                 "statistics": {
            #                     "No": 0,
            #                     "Yes": 0,
            #                     "others": 0
            #                 },
            #                 "text": {
            #                     "No": [],
            #                     "Yes": [],
            #                     "others": []
            #                 }
            #             }
            #         }
            #     }
            #     results_dict["result_per_chunk"].update(chunk_dict)
            
            question_dict = {
                f"question{i}": {
                    "question_content": question,
                    "prompt_content": this_prompt_no_context,
                    "result": results_dict
                }
            }
            
            device_dict.update(question_dict)
        
        data_json["devices"][device] = device_dict
    
    return data_json

def select_llm(model_name, temp):
    # [ARTIFACT-OFF] # OpenAI GPT models
    # [ARTIFACT-OFF] if model_name in ("gpt-4o-mini", "gpt-5-mini", "gpt-5"):
        # [ARTIFACT-OFF] llm = OpenAI(api_key = os.environ.get("OPENAI_API_KEY"))
    # [ARTIFACT-OFF] # Google Gemini models
    # [ARTIFACT-OFF] elif model_name == "gemini-2.0-flash" or model_name == "gemini-2.5-flash":
        # [ARTIFACT-OFF] llm = genai.Client(api_key=os.environ.get("GEMINI_NEW_API_KEY"))
    # [ARTIFACT-OFF] elif model_name == "claude-3-5-haiku-20241022" or model_name == "claude-3-haiku-20240307":
        # [ARTIFACT-OFF] llm = anthropic.Anthropic()
    # [ARTIFACT-OFF] elif model_name == "deepseek-chat":
        # [ARTIFACT-OFF] llm = OpenAI(api_key=os.environ.get("DEEPSEEK_API_KEY"), base_url="https://api.deepseek.com")
    # [ARTIFACT-OFF] elif model_name == "llama-4-maverick":
        # [ARTIFACT-OFF] llm = Together(api_key=os.environ.get("TOGETHER_API_KEY"))
    # [ARTIFACT-OFF] else:
        # [ARTIFACT-OFF] if model_name == "llama_31_8b":
            # [ARTIFACT-OFF] llm = ChatDartmouth(model_name="llama-3-1-8b-instruct", temperature=temp)
            # [ARTIFACT-OFF] print("Initialized client")
        # [ARTIFACT-OFF] elif model_name == "llama_32_11b_vision":
            # [ARTIFACT-OFF] llm = ChatDartmouth(model_name="llama-3-2-11b-vision-instruct", temperature=temp)

    llm = DummyModel(model_name)  # [ARTIFACT-DUMMY]
    return llm


# Call Langchain Dartmouth
def invoke_llm(prompt, llm):

    try:
        response = llm.invoke(prompt)
        response_content = response.content
    except Exception as e:
        print(f"- An error occurred while processing the prompt: -\n {prompt}")
        print(f"- Error: {type(e).__name__}: {e}")
        print(f'- Traceback: -')
        traceback.print_exc() 
        sys.exit(1)

    return response_content


# Not used anymore. - Nov 8, 2025
def call_gpt(prompt, client):
    response = client.chat.completions.create(
        model = "gpt-4o-mini",
        messages=[
            {
                "role": "user",
                "content": prompt,
            }
        ]
    )
    response_message_content = response.choices[0].message.content
    return response_message_content


# this below function was originally used to call openai API
# role_system_content = "You are an expert in privacy and security for smart-home devices. "
def call_openai(prompt, client, model_name, temp):
    if model_name == "gpt-4o-mini":
        response = client.chat.completions.create(
            model = model_name, #gpt-4o-mini
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            temperature = temp
            # top_p = top_p
        )
        response_message_content = response.choices[0].message.content
    elif model_name == "gpt-5-mini" or model_name == "gpt-5":
        response = client.responses.create(
            model=model_name,
            input=prompt
            )

        response_message_content = response.output[1].content[0].text
    return response_message_content

def call_gemini(prompt, client, model, temp):
    if model == "gemini-2.0-flash":
        response = client.models.generate_content(
            model=model, #"gemini-2.0-flash",
            contents=prompt,
            config=types.GenerateContentConfig(temperature=temp)
        )
    elif model == "gemini-2.5-flash":
        # time.sleep(5)          # ATTENTION: Sleeping 10 sec to avoid the Gemini rate limit.
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=temp,
                thinking_config=types.ThinkingConfig(thinking_budget=0)
                # Turned OFF the thinking mode
                ),
        )
    return response.text

def call_anthropic(prompt, client, model, temp):
    message = client.messages.create(
        model=model,   #"claude-3-5-haiku-20241022", #"claude-3-7-sonnet-20250219"
        max_tokens=30,
        temperature=temp,
        messages=[{"role": "user", "content": [{"type": "text", "text": prompt}]}]
    )
    # print(message)
    return message.content[0].text

def call_together_ai(prompt, client, model_name, temp):
    # time.sleep(5)          # ATTENTION: Sleeping 10 sec to avoid the Together rate limit.
    if model_name == "llama-4-maverick":
        try:
            response = client.chat.completions.create(
                model = "meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8",
                messages = [{"role": "user", "content": prompt}],
                temperature = temp
            )
            response_content = response.choices[0].message.content
        except error.InvalidRequestError as e:
            print("="*60)
            print(f"!!! TogetherAI Error (400 - InvalidRequestError) !!!")
            print(f"Model: {model_name}")
            print(f"Temperature: {temp}")
            print(f"Error Details: {e}")
            print(f"--- FAILING PROMPT (first 1000 chars) ---")
            print(str(prompt)[:1000] + "...") # Print first 1000 chars
            print(f"--- END OF FAILING PROMPT ---")
            print("="*60)
        except Exception as e:
            # Catch any other potential API errors (e.g., 429 Rate Limit, 500 Server Error)
            print("="*60)
            print(f"!!! An Unexpected API Error Occurred !!!")
            print(f"Model: {model_name}")
            print(f"Error Type: {type(e)}")
            print(f"Error Details: {e}")
            print(f"--- FAILING PROMPT (first 1000 chars) ---")
            print(str(prompt)[:1000] + "...")
            print(f"--- END OF FAILING PROMPT ---")
            print("="*60)
            # response_content remains None

    else:
        # This handles the case where model_name is not the one this function supports
        # This prevents an UnboundLocalError that would happen in your original code
        print(f"Warning: call_together_ai was called with an unsupported model_name: {model_name}")
        # response_content remains None

    return response_content

    # return response.choices[0].message.content

def call_deepseek(prompt, client, model, temp):
    response = client.chat.completions.create(
        model=model,
            messages=[
                # {"role": "system", "content": "You are a helpful assistant"},
                {"role": "user", "content": prompt},
            ],
            stream=False,
            temperature=temp,
        )
    return response.choices[0].message.content

def query(model_name, devices_path, prompt_template_dir, questions_dir, chunks_dir, chunking, temperature, num_of_each_request):
    data_json = initialize_json(model_name, devices_path, prompt_template_dir, questions_dir, chunks_dir, chunking, temperature)
    
    count_total_requests = 0
    start_time = time.time()

    llm = select_llm(model_name, temperature)

    if chunking != "no_context":
        sys.exit("Chunking is NOT \"no_context\", please check the code.")
        quit()

    d = 0
    for device in data_json["devices"]:
        d += 1
        # if d%2 == 0:
        #     print("Rest for 100 seconds ...")
        #     time.sleep(100)
        # if d != 1: 
            # print("Rest for 60 seconds ...")
            # time.sleep(60)

        print(f"Processing No.{d} device: {device}; chunk size: {chunking}")
        for question in data_json["devices"][device]:
            print(f"  -  {question}...")
            
            this_prompt = data_json["devices"][device][question]["prompt_content"]

            for i in range(num_of_each_request):

                # time.sleep(0.5)
                if i == num_of_each_request-1:
                    print(i, end=". ")
                else:
                    print(i, end=", ")

                count_total_requests += 1


                # [ARTIFACT-OFF] # invoke llm clients
                # [ARTIFACT-OFF] if model_name in ("gpt-4o-mini", "gpt-5-mini", "gpt-5"):
                    # [ARTIFACT-OFF] response_text = call_openai(this_prompt, llm, model_name, temperature)
                # [ARTIFACT-OFF] elif model_name == "gemini-2.0-flash" or model_name == "gemini-2.5-flash":
                    # [ARTIFACT-OFF] response_text = call_gemini(this_prompt, llm, model_name, temp=temperature)
                # [ARTIFACT-OFF] elif model_name == "claude-3-5-haiku-20241022" or model_name == "claude-3-haiku-20240307":
                    # [ARTIFACT-OFF] response_text = call_anthropic(this_prompt, llm, model_name, temp=temperature)
                # [ARTIFACT-OFF] elif model_name == "deepseek-chat":
                    # [ARTIFACT-OFF] response_text = call_deepseek(this_prompt, llm, model_name, temp=temperature)
                # [ARTIFACT-OFF] elif model_name == "llama-4-maverick":
                        # [ARTIFACT-OFF] response_text = call_together_ai(this_prompt, llm, model_name, temp=temperature)
                # [ARTIFACT-OFF] else:
                    # [ARTIFACT-OFF] # print(this_prompt)
                    # [ARTIFACT-OFF] response_text = invoke_llm(this_prompt, llm)
                    # [ARTIFACT-OFF] # print(f"finished round{i}")
                response_text = llm.respond(device, question, i)  # [ARTIFACT-DUMMY]

                if response_text == "Yes" or "Yes" in response_text:
                    data_json["devices"][device][question]["result"]["statistics"]["Yes"] += 1
                    data_json["devices"][device][question]["result"]["statistics"]["total_responses"] += 1
                elif response_text == "No" or "No" in response_text:
                    data_json["devices"][device][question]["result"]["statistics"]["No"] += 1
                    data_json["devices"][device][question]["result"]["statistics"]["total_responses"] += 1  
                elif response_text == "Unknown" or "Unknown" in response_text:
                    data_json["devices"][device][question]["result"]["statistics"]["Unknown"] += 1
                    data_json["devices"][device][question]["result"]["statistics"]["total_responses"] += 1


    end_time = time.time()

    total_request_num = count_total_requests
    total_time_cost = round(end_time - start_time, 3)
    time_cost_per_request = round(total_time_cost / total_request_num, 3)
    data_json["parameters"]["total_request_num"] = total_request_num
    data_json["parameters"]["total_time_cost"] = round(total_time_cost, 3)
    data_json["parameters"]["time_cost_per_request"] = round(time_cost_per_request, 3)

    print(f"\nQuery finished: {device} {chunking} Time taken: {total_time_cost} seconds. Total requests made: {count_total_requests}. Average time per request: {time_cost_per_request} seconds")

    return data_json


# aggregate results of each chunk to get final result for each question

def aggregate_results(data_json):
    for device in data_json["devices"]:
        for question in data_json["devices"][device]:
            
            yes_count = data_json["devices"][device][question]["result"]["statistics"]["Yes"]
            no_count = data_json["devices"][device][question]["result"]["statistics"]["No"]
            unknown_count = data_json["devices"][device][question]["result"]["statistics"]["Unknown"]
            
            if yes_count >= no_count and yes_count >= unknown_count:
                question_result = "Yes"
            elif no_count >= yes_count and no_count >= unknown_count:
                question_result = "No"
            else:
                question_result = "Unknown"
            
            
            # for chunk in data_json["devices"][device][question]["result"]["result_per_chunk"]:
            #     chunk_yes_count = data_json["devices"][device][question]["result"]["result_per_chunk"][chunk]["response"]["statistics"]["Yes"]
            #     chunk_no_count = data_json["devices"][device][question]["result"]["result_per_chunk"][chunk]["response"]["statistics"]["No"]
            #     others_count = data_json["devices"][device][question]["result"]["result_per_chunk"][chunk]["response"]["statistics"]["others"]

            #     chunk_result = "Yes" if chunk_yes_count > chunk_no_count else "No"

            #     data_json["devices"][device][question]["result"]["result_per_chunk"][chunk].update({"chunk_result": chunk_result})

            #     if chunk_result == "Yes":
            #         question_result = "Yes"
            
            data_json["devices"][device][question]["result"]["statistics"]["aggregated_result"] = question_result

    return data_json


# write the data_json to file
# save the file to the results directory
def save_data_json(model_name, results_folder_dir, data_json):
    if not os.path.exists(results_folder_dir):
        os.makedirs(results_folder_dir)
    
    results_dir = results_folder_dir + model_name + "/" + str(data_json["parameters"]["chunking"]) + "/"

    # create the file name

    # use the questions.txt file name to name the json file. for example, "boolean_questions_selected_data_types".
    # questions_set_name = os.path.splitext(os.path.basename(questions_dir))[0]
    # use the chunks directory name to name the json file. for example, "raw_chunks_size_600".
    # chunk_set_name = os.path.basename(chunks_dir.strip("/"))

    # devices_set_name = ""
    # for i in devices_list:
        # devices_set_name = devices_set_name + i + "_"

    save_file_name = model_name + "_no_context_json.txt"

    new_file_dir = os.path.join(results_dir, save_file_name)
    if os.path.exists(new_file_dir):
        print("Warning: File already exists. Writing a new file with suffix '_1'.")
        new_file_dir = new_file_dir.replace(".txt", "_1.txt")
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)
    
    with open(new_file_dir, 'x', encoding='utf-8') as file:
        file.write(json.dumps(data_json, ensure_ascii=False, indent=4))

    print(f"File saved to: {new_file_dir}")




def main():
    parser = argparse.ArgumentParser(description='Query Langchain Dartmouth')

    parser.add_argument('model_name', type=str, default="llama", help='Model name')
    parser.add_argument('prompt_template_dir', type=str, help='Prompt template directory')
    parser.add_argument('devices_path', type=str, help='Path of the devices list file')
    parser.add_argument('questions_dir', type=str, help='Directory of the questions list')
    parser.add_argument('results_folder_dir', type=str, default="../../data/results/", help='Results folder directory')
    parser.add_argument('chunking', type=str, default="no_context", help='Chunking method')
    parser.add_argument('chunks_dir', type=str, default="no_context", help='Chunks directory')
    parser.add_argument('temperature', type=float, default=0, help='Temperature of the LLM')
    parser.add_argument('num_of_each_request', type=int, default=3, help='Number of each request')  # Per prompt, repeatly run how many times

    args = parser.parse_args()

    data_json = query(args.model_name, args.devices_path, args.prompt_template_dir, args.questions_dir, args.chunks_dir, args.chunking, args.temperature, args.num_of_each_request)

    data_json = aggregate_results(data_json)

    save_data_json(args.model_name, args.results_folder_dir, data_json)

if __name__ == "__main__":
    main()