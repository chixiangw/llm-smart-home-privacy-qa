# ------------------------------------------------------------------------------------------------
# ARTIFACT COPY. This is the query script used for the paper, with marked changes:
#   [ARTIFACT-OFF]      original lines that call online LLMs, commented out (not deleted);
#   [ARTIFACT-DUMMY]    added lines that use the dummy model (pipeline/dummy_model.py) instead;
# Comment lines that named the author or described how the usage text was written were removed.
# All other lines are unchanged. To query the real LLMs again: delete the [ARTIFACT-DUMMY] lines,
# uncomment the [ARTIFACT-OFF] lines, install the packages that these lines import, and set the API keys
# as environment variables.
# ------------------------------------------------------------------------------------------------

# Query Langchain Dartmouth

# Check run_in_batches.sh for specific parameters and commands to run this script.

# The sets of paramaters in: ../files/parameters_sets/

import os
import sys
import json
import time
import random
import argparse
import traceback
# [ARTIFACT-OFF] from langchain_dartmouth.llms import ChatDartmouth, ChatDartmouthCloud
# [ARTIFACT-OFF] # from langchain_openai import OpenAI

# [ARTIFACT-OFF] from openai import OpenAI
# [ARTIFACT-OFF] from google import genai
# [ARTIFACT-OFF] from google.genai import types
# [ARTIFACT-OFF] import anthropic
# [ARTIFACT-OFF] from together import Together
from dummy_model import DummyModel  # [ARTIFACT-DUMMY]


# model name to fill in the json file information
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

# prompts
def assemble_prompt(prompt_template, chunk, question):
    prompt = prompt_template.format(chunk=chunk, question=question)

    return prompt


import unicodedata

# initialize json
def initialize_json(model, devices_list, prompt_template_dir, questions_dir, chunks_dir, chunking, answer_mode, temperature):
    questions = get_questions_list(questions_dir)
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
                    "answer_mode": answer_mode,
                    "temperature": temperature,
                    "top_p": "Default",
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

        # get the chunk files
        # chunk_files = os.listdir(f"{chunks_dir}{device}_chunks/")
        if chunking == 'wholedoc':
            chunk_files = f"{chunks_dir}"
        else:
            print("chunking method is not 'wholedoc', this script is only supposed to run no chunking method.")
            print("the parameter 'chunking' is: ", chunking)
            sys.exit(1)
        # chunk_files.sort()
        
        for i, question in enumerate(questions, start=1):
            results_dict = {"statistics": {"aggregated_result": "",
                                        "total_responses": 0,
                                        "Yes": 0,
                                        "No": 0, 
                                        "Unknown": 0,
                                        "Others": 0},
                            "result_per_chunk": {}
                            }    

            # for j, chunk_file in enumerate(chunk_files, start=1):
            with open(chunks_dir, 'r', encoding='utf-8') as file:
                chunk_content = file.read().strip()
                # chunk_content = unicodedata.normalize("NFKD", chunk_content).encode("ascii", "ignore").decode("ascii")

                if i == 1:
                    clean_text = chunk_content.encode("utf-8", "ignore").decode("utf-8")
                    # print(clean_text[:500])
                    for l, char in enumerate(clean_text):
                        if ord(char) > 127:
                            print(f"Odd char at index {l}: {repr(char)} (Unicode: {ord(char)})")
            
            this_prompt = assemble_prompt(prompt_template, chunk_content, question)
            
            chunk_dict = {
                f"wholedoc": {
                    "prompt_name": f"{device}_question{i}_wholedoc",
                    "chunk_content": chunk_content,
                    "prompt": this_prompt,
                    "response": {
                        "statistics": {
                            "Yes": 0,
                            "No": 0,
                            "Unknown": 0,
                            "Others": 0
                        },
                        "text": {
                            "Yes": [],
                            "No": [],
                            "Unknown": [],
                            "Others": []
                        }
                    }
                }
            }
            results_dict["result_per_chunk"].update(chunk_dict)
            
            question_dict = {
                f"question{i}": {
                    "question_content": question,
                    "result": results_dict
                }
            }
            
            device_dict.update(question_dict)
        
        data_json["devices"][device] = device_dict
    
    return data_json


def select_llm(model_name, temp):
    # [ARTIFACT-OFF] if model_name in ("gpt-4o-mini", "gpt-5-mini", "gpt-5"):
        # [ARTIFACT-OFF] llm = OpenAI(api_key = os.environ.get("OPENAI_API_KEY"))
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
            # [ARTIFACT-OFF] print(f"Initialized client: {model_name}")
        # [ARTIFACT-OFF] elif model_name == "llama_32_11b_vision":
            # [ARTIFACT-OFF] llm = ChatDartmouth(model_name="llama-3-2-11b-vision-instruct", temperature=temp)
        # [ARTIFACT-OFF] # elif model_name == "dart_gemini1.5pro":
        # [ARTIFACT-OFF] #     llm = ChatDartmouthCloud(model_name="google_genai.gemini-1.5-pro-002", temperature=temp)
        # [ARTIFACT-OFF] # elif model_name == "dart_gpt4omini":
        # [ARTIFACT-OFF] #     llm = ChatDartmouthCloud(model_name="openai.gpt-4o-mini-2024-07-18", temperature=temp)
        
        # [ARTIFACT-OFF] # use Dartmouth chat API
        # [ARTIFACT-OFF] # chat_dartmouth_model_list = ChatDartmouthCloud.list()
        # [ARTIFACT-OFF] # matching_name = [item['name'] for item in chat_dartmouth_model_list if model_name in item['name']][0]
        # [ARTIFACT-OFF] # llm = ChatDartmouthCloud(model_name=matching_name)

    llm = DummyModel(model_name)  # [ARTIFACT-DUMMY]
    return llm

# Call Langchain Dartmouth
def invoke_llm(prompt, llm):
    try:
        # print("test point: Started invoking")
        response = llm.invoke(prompt)
        # print("test point: Finished invoking")
        response_content = response.content
    except Exception as e:
        print(f"- An error occurred while processing the prompt: -\n {prompt}")
        print(f"- Error: {type(e).__name__}: {e}")
        print(f'- Traceback: -')
        traceback.print_exc() 
        sys.exit(1)

    return response_content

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

min_sleep_time = 1  # Minimum sleep time in seconds
max_sleep_time = 120 # Maximum sleep time in seconds

def call_gemini(prompt, client, model, temp):
    if model == "gemini-2.0-flash":
        response = client.models.generate_content(
            model=model, #"gemini-2.0-flash",
            contents=prompt,
            config=types.GenerateContentConfig(temperature=temp)
        )
    elif model == "gemini-2.5-flash":
        # random_sleep_duration = random.uniform(min_sleep_time, max_sleep_time)
        # random_sleep_duration = random.randint(min_sleep_time, max_sleep_time)
        # print(f"Sleeping for {random_sleep_duration:.2f} seconds...")
        # time.sleep(random_sleep_duration)
        time.sleep(2)          # ATTENTION: Sleeping 10 sec to avoid the Gemini rate limit.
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
    time.sleep(1)          # ATTENTION: Sleeping 10 sec to avoid the Together rate limit.
    if model_name == "llama-4-maverick":
        response = client.chat.completions.create(
            model = "meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8",
            messages = [{"role": "user", "content": prompt}],
            temperature = temp
        )
    return response.choices[0].message.content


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

def query(model_name, devices_list, prompt_template_dir, questions_dir, chunks_dir, chunking, temperature, num_of_each_request, answer_mode):
    data_json = initialize_json(model_name, devices_list, prompt_template_dir, questions_dir, chunks_dir, chunking, answer_mode, temperature)
    
    count_total_requests = 0
    start_time = time.time()

    llm = select_llm(model_name, temperature)

    for device in data_json["devices"]:
        print(f"Processing device: {device}; chunk size: {chunking}")
        for question in data_json["devices"][device]:
            print(f"  -  {question}...", end=" ")
            for chunk in data_json["devices"][device][question]["result"]["result_per_chunk"]:
                this_prompt = data_json["devices"][device][question]["result"]["result_per_chunk"][chunk]["prompt"]

                for i in range(num_of_each_request):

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
                        data_json["devices"][device][question]["result"]["result_per_chunk"][chunk]["response"]["statistics"]["Yes"] += 1
                        data_json["devices"][device][question]["result"]["result_per_chunk"][chunk]["response"]["text"]["Yes"].append(response_text)
                        data_json["devices"][device][question]["result"]["statistics"]["Yes"] += 1
                        data_json["devices"][device][question]["result"]["statistics"]["total_responses"] += 1
                    elif response_text == "No" or "No" in response_text:
                        data_json["devices"][device][question]["result"]["result_per_chunk"][chunk]["response"]["statistics"]["No"] += 1
                        data_json["devices"][device][question]["result"]["result_per_chunk"][chunk]["response"]["text"]["No"].append(response_text)
                        data_json["devices"][device][question]["result"]["statistics"]["No"] += 1
                        data_json["devices"][device][question]["result"]["statistics"]["total_responses"] += 1  
                    elif response_text == "Unknown" or "Unknown" in response_text:
                        data_json["devices"][device][question]["result"]["result_per_chunk"][chunk]["response"]["statistics"]["Unknown"] += 1
                        data_json["devices"][device][question]["result"]["result_per_chunk"][chunk]["response"]["text"]["Unknown"].append(response_text)
                        data_json["devices"][device][question]["result"]["statistics"]["Unknown"] += 1
                        data_json["devices"][device][question]["result"]["statistics"]["total_responses"] += 1
                    else:
                        data_json["devices"][device][question]["result"]["result_per_chunk"][chunk]["response"]["statistics"]["Others"] += 1
                        data_json["devices"][device][question]["result"]["result_per_chunk"][chunk]["response"]["text"]["Others"].append(response_text)
                        data_json["devices"][device][question]["result"]["statistics"]["Others"] += 1
                        data_json["devices"][device][question]["result"]["statistics"]["total_responses"] += 1
                        # print(f"{device} {question} {chunk} \nprompt: {prompt}\nresponse_text: {response_text}\n -----------------")
            print("done.")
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

def aggregate_results(data_json, answer_mode):
    for device in data_json["devices"]:
        for question in data_json["devices"][device]:

            yes_chunks = 0
            no_chunks = 0
            unknown_chunks = 0
            
            for chunk in data_json["devices"][device][question]["result"]["result_per_chunk"]:
                # process the result for each chunk. 
                # Each chunk is passed to LLM 3 times and get three results for each chunk.

                chunk_yes_count = data_json["devices"][device][question]["result"]["result_per_chunk"][chunk]["response"]["statistics"]["Yes"]
                chunk_no_count = data_json["devices"][device][question]["result"]["result_per_chunk"][chunk]["response"]["statistics"]["No"]
                chunk_unknown_count = data_json["devices"][device][question]["result"]["result_per_chunk"][chunk]["response"]["statistics"]["Unknown"]
                # chunk_result = ""

                if answer_mode == "2way":
                    if chunk_yes_count >= chunk_no_count:
                        chunk_result = "Yes"
                        yes_chunks += 1
                    else: 
                        chunk_result = "No"
                        no_chunks += 1
                elif answer_mode == "3way":
                    if chunk_yes_count > chunk_no_count and chunk_yes_count >= chunk_unknown_count:
                        chunk_result = "Yes"
                        yes_chunks += 1
                    elif chunk_no_count > chunk_yes_count and chunk_no_count > chunk_unknown_count:
                        chunk_result = "No"
                        no_chunks += 1
                    else:
                        chunk_result = "Unknown"
                        unknown_chunks += 1
                try:
                    data_json["devices"][device][question]["result"]["result_per_chunk"][chunk].update({"chunk_result": chunk_result})
                except Exception as e:
                    print(f"the problematic chunk information: {data_json["devices"][device][question]["result"]["result_per_chunk"][chunk]} \n - chunk_yes_count = {chunk_yes_count}, chunk_no_count = {chunk_no_count}, chunk_unknown_count = {chunk_unknown_count}")
                    print(e)

            data_json["devices"][device][question]["result"]["statistics"].update({"yes_chunks": yes_chunks})
            data_json["devices"][device][question]["result"]["statistics"].update({"no_chunks": no_chunks})
            data_json["devices"][device][question]["result"]["statistics"].update({"unknown_chunks": unknown_chunks})

            if answer_mode == "2way":
                if yes_chunks > 0:
                    question_result = "Yes"
                else:
                    question_result = "No"
            elif answer_mode == "3way":
                if  yes_chunks > 0 and yes_chunks >= no_chunks:
                    question_result = "Yes"
                elif no_chunks > 0 and yes_chunks < no_chunks:
                    question_result = "No"
                # in case num_of_chunk_result_is_yes == num_of_chunk_result_is_no, question_result = "Unknown". 
                else:
                    question_result = "Unknown" 

            data_json["devices"][device][question]["result"]["statistics"]["aggregated_result"] = question_result

    return data_json


# write the data_json to file
# save the file to the results directory
def save_data_json(model_name, questions_dir, chunks_dir, results_folder_dir, devices_list, data_json):
    if not os.path.exists(results_folder_dir):
        os.makedirs(results_folder_dir)
    
    results_dir = results_folder_dir + model_name + "/" # + str(data_json["parameters"]["chunking"]) + "/"

    # create the file name
    # use the questions.txt file name to name the json file. for example, "boolean_questions_selected_data_types".
    # questions_set_name = os.path.splitext(os.path.basename(questions_dir))[0]
    # use the chunks directory name to name the json file. for example, "raw_chunks_size_600".
    # chunk_set_name = os.path.basename(chunks_dir.strip("/"))

    save_file_name = os.path.basename(chunks_dir).split('.')[0] + "_json.txt"

    new_file_dir = os.path.join(results_dir, save_file_name)
    if os.path.exists(new_file_dir):
        new_file_dir = new_file_dir.replace(".txt", "_1.txt")
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)
    
    # specify to avoid weird 'Unicode escape sequence' in the json.txt files.
    try:
        with open(new_file_dir, 'x', encoding='utf-8') as file:
            file.write(json.dumps(data_json, ensure_ascii=False, indent=4))
    except Exception as e:
        print(f"Failed to save to: {new_file_dir}")
        print(f"Exception: {e}")

    print(f"File saved to: {new_file_dir}")


def main():

    parser = argparse.ArgumentParser(description='Query Langchain Dartmouth')

    parser.add_argument('model_name', type=str, default="llama", help='Model name')
    parser.add_argument('devices_list', type=str, help='List of devices')
    parser.add_argument('prompt_template_dir', type=str, help='Prompt template directory')
    parser.add_argument('questions_dir', type=str, help='Questions directory')
    parser.add_argument('chunks_dir', type=str, help='Chunks directory')
    parser.add_argument('results_folder_dir', type=str, default="../../data/results/", help='Results folder directory')
    parser.add_argument('chunking', type=str, default="markdown_chunking", help='Chunking method')
    parser.add_argument('answer_mode', type=str, default="2way", help='2way or 3way answer')
    parser.add_argument('temperature', type=float, default=0, help='Temperature of the LLM')
    # parser.add_argument('top_p', type=float, default=1, help='parameter top_p')
    parser.add_argument('num_of_each_request', type=int, default=3, help='Number of repeating of each query')

    args = parser.parse_args()
    # spli the devices_list by comma, and remove the empty string, and strip the white space
    devices_list = [device.strip() for device in args.devices_list.split(',') if device.strip()]

    data_json = query(args.model_name, devices_list, args.prompt_template_dir, args.questions_dir, args.chunks_dir, args.chunking, args.temperature, args.num_of_each_request, args.answer_mode)

    data_json = aggregate_results(data_json, args.answer_mode)

    save_data_json(args.model_name, args.questions_dir, args.chunks_dir, args.results_folder_dir, devices_list, data_json)


if __name__ == "__main__":
    main()