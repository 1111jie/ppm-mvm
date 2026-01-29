import subprocess
import os
import json
import logging
import concurrent.futures
import time
import re
import inspect


def init_client(cfg):
    global client
    if cfg.model.startswith("gpt"):
        from openai import OpenAI
        assert os.getenv('OPENAI_API_KEY') is not None, "sk-EFprUUbjda5ByYMH8fEb989b92514cD787A6E3Cb50Ae21F1"
        client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
    elif cfg.model.startswith("deepseek"):
        from openai import OpenAI
        assert os.getenv('DASHSCOPE_API_KEY') is not None, "sk-EFprUUbjda5ByYMH8fEb989b92514cD787A6E3Cb50Ae21F1"
        client = OpenAI(
            # 若没有配置环境变量，请用百炼API Key将下行替换为：api_key="sk-xxx",
            api_key=os.getenv("DASHSCOPE_API_KEY"),
            # 如何获取API Key：https://help.aliyun.com/zh/model-studio/developer-reference/get-api-key
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
        )
    elif cfg.model.startswith("qwen"):
        from openai import OpenAI
        assert os.getenv('DASHSCOPE_API_KEY') is not None, "sk-EFprUUbjda5ByYMH8fEb989b92514cD787A6E3Cb50Ae21F1"
        client = OpenAI(
            # 若没有配置环境变量，请用百炼API Key将下行替换为：api_key="sk-xxx",
            api_key=os.getenv("DASHSCOPE_API_KEY"),
            # 如何获取API Key：https://help.aliyun.com/zh/model-studio/developer-reference/get-api-key
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
        )

    elif cfg.model.startswith("o3"):
        from openai import OpenAI
        assert os.getenv('OPENAI_API_KEY') is not None, "sk-EFprUUbjda5ByYMH8fEb989b92514cD787A6E3Cb50Ae21F1"
        client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
    elif cfg.model.startswith("GLM"):
        from zhipuai import ZhipuAI
        zhipu_api_key = os.getenv('ZHIPU_AI_API_KEY')
        print("ZHIPU_AI_API_KEY:", zhipu_api_key)
        assert os.getenv('ZHIPU_AI_API_KEY') is not None, "46ad32b8b0f006ea78637acfd1109538.myK9JeTA32cTd72v"
        zhipu_api_key = os.getenv('ZHIPU_AI_API_KEY')
        print(zhipu_api_key)
        client = ZhipuAI(api_key=zhipu_api_key)
    elif cfg.model.startswith("claude"):
        from openai import OpenAI
        assert os.getenv('OPENAI_API_KEY') is not None, "sk-EFprUUbjda5ByYMH8fEb989b92514cD787A6E3Cb50Ae21F1"
        client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
    else:
        from openai import OpenAI
        # We use llama api here. See the available models at https://docs.llama-api.com/quickstart#available-models
        assert os.getenv('LLAMA_API_KEY') is not None, "Please set the environment variable LLAMA_API_KEY"
        client = OpenAI(
            api_key=os.getenv('LLAMA_API_KEY'),
            base_url="https://api.llama-api.com"
        )


def init_voting_clients(voting_models):
    """初始化投票用的多个LLM客户端"""
    voting_clients = {}

    for model in voting_models:
        if model.startswith("gpt"):
            from openai import OpenAI
            voting_clients[model] = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
        elif model.startswith("deepseek"):
            from openai import OpenAI
            voting_clients[model] = OpenAI(
                api_key=os.getenv("DASHSCOPE_API_KEY"),
                base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
            )
        elif model.startswith("qwen"):
            from openai import OpenAI
            voting_clients[model] = OpenAI(
                api_key=os.getenv("DASHSCOPE_API_KEY"),
                base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
            )
        elif model.startswith("GLM"):
            from zhipuai import ZhipuAI
            voting_clients[model] = ZhipuAI(api_key=os.getenv('ZHIPU_AI_API_KEY'))

    return voting_clients


def voting_chat_completion(client, model: str, messages: list[dict], temperature: float = 0.3) -> str:
    """单个投票客户端的聊天完成"""
    for attempt in range(5):
        try:
            if "GLM" in model:
                response = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=min(temperature, 1.0)
                )
            else:
                response = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature
                )
            return response.choices[0].message.content
        except Exception as e:
            logging.warning(f"Voting model {model} attempt {attempt + 1} failed: {e}")
            time.sleep(1)

    logging.error(f"Voting model {model} failed after 5 attempts")
    return None


def multi_model_voting(voting_clients, messages_list: list[dict], temperature: float = 0.3):
    """多模型并行投票"""
    results = {}

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(voting_clients)) as executor:
        future_to_model = {
            executor.submit(voting_chat_completion, client, model, messages_list, temperature): model
            for model, client in voting_clients.items()
        }

        for future in concurrent.futures.as_completed(future_to_model):
            model = future_to_model[future]
            try:
                result = future.result()
                if result:
                    results[model] = result
            except Exception as e:
                logging.error(f"Model {model} voting failed: {e}")

    return results


def file_to_string(filename):
    with open(filename, 'r') as file:
        return file.read()


def filter_traceback(s):
    lines = s.split('\n')
    filtered_lines = []
    for i, line in enumerate(lines):
        if line.startswith('Traceback'):
            for j in range(i, len(lines)):
                if "Set the environment variable HYDRA_FULL_ERROR=1" in lines[j]:
                    break
                filtered_lines.append(lines[j])
            return '\n'.join(filtered_lines)
    return ''  # Return an empty string if no Traceback is found


def block_until_running(stdout_filepath, log_status=False, iter_num=-1, response_id=-1):
    # Ensure that the evaluation has started before moving on
    while True:
        log = file_to_string(stdout_filepath)
        if len(log) > 0:
            if log_status and "Traceback" in log:
                logging.info(f"Iteration {iter_num}: Code Run {response_id} execution error!")
            else:
                logging.info(f"Iteration {iter_num}: Code Run {response_id} successful!")
            break


def extract_description(response: str) -> tuple[str, str]:
    # Regex patterns to extract code description enclosed in GPT response, it starts with ‘<start>’ and ends with ‘<end>’
    pattern_desc = [r'<start>(.*?)```python', r'<start>(.*?)<end>']
    for pattern in pattern_desc:
        desc_string = re.search(pattern, response, re.DOTALL)
        desc_string = desc_string.group(1).strip() if desc_string is not None else None
        if desc_string is not None:
            break
    return desc_string


def multi_chat_completion(messages_list: list[list[dict]], n, model, temperature):
    """
    An example of messages_list:

    messages_list = [
        [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello!"},
        ],
        [
            {"role": "system", "content": "You are a knowledgeable guide."},
            {"role": "user", "content": "How are you?"},
        ],
        [
            {"role": "system", "content": "You are a witty comedian."},
            {"role": "user", "content": "Tell me a joke."},
        ]
    ]
    param: n: number of responses to generate for each message in messages_list
    """
    # If messages_list is not a list of list (i.e., only one conversation), convert it to a list of list
    assert isinstance(messages_list, list), "messages_list should be a list."
    if not isinstance(messages_list[0], list):
        messages_list = [messages_list]

    if len(messages_list) > 1:
        assert n == 1, "Currently, only n=1 is supported for multi-chat completion."

    if "gpt" in model:
        # 为 GPT 模型也使用同样的复制策略
        original_messages = messages_list.copy()
        messages_list = []
        for _ in range(n):
            messages_list.extend(original_messages)
        n = 1
    else:
        # 原有的非 GPT 模型处理
        messages_list *= n
        n = 1

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        args = [(n, messages, model, temperature) for messages in messages_list]
        choices = executor.map(lambda p: chat_completion(*p), args)

    contents: list[str] = []
    for choice in choices:
        for c in choice:
            contents.append(c.message.content)

    return contents

def chat_completion(n: int, messages: list[dict], model: str, temperature: float) -> list[dict]:
    """
    Generate n responses using OpenAI Chat Completions API
    """

    for attempt in range(1000):
        try:
            if "gpt" in model:
                response_cur = client.chat.completions.create(model=model, messages=messages, temperature=temperature,
                                                              n=n)
            else:
                assert n == 1
                if "GLM" in model:
                    response_cur = client.chat.completions.create(model=model, messages=messages,
                                                                  temperature=min(temperature, 1.))
                else:
                    response_cur = client.chat.completions.create(model=model, messages=messages,
                                                                  temperature=temperature)
            break
        except Exception as e:
            logging.info(f"Attempt {attempt + 1} failed with error: {e}")
            time.sleep(1)
    if response_cur is None:
        logging.info("Code terminated due to too many failed attempts!")
        exit()

    return response_cur.choices


def extract_code_from_generator(content):
    """Extract code from the response of the code generator."""
    pattern_code = r'```python(.*?)```'
    code_string = re.search(pattern_code, content, re.DOTALL)
    code_string = code_string.group(1).strip() if code_string is not None else None
    if code_string is None:
        # Find the line that starts with "def" and the line that starts with "return", and extract the code in between
        lines = content.split('\n')
        start = None
        end = None
        for i, line in enumerate(lines):
            if line.startswith('def'):
                start = i
            if 'return' in line:
                end = i
                break
        if start is not None and end is not None:
            code_string = '\n'.join(lines[start:end + 1])

    if code_string is None:
        return None
    # Add import statements if not present
    if "np" in code_string:
        code_string = "import numpy as np\n" + code_string
    if "torch" in code_string:
        code_string = "import torch\n" + code_string
    return code_string


def filter_code(code_string):
    """Remove lines containing signature and import statements."""
    lines = code_string.split('\n')
    filtered_lines = []
    for line in lines:
        if line.startswith('def'):
            continue
        elif line.startswith('import'):
            continue
        elif line.startswith('from'):
            continue
        elif line.startswith('return'):
            filtered_lines.append(line)
            break
        else:
            filtered_lines.append(line)
    code_string = '\n'.join(filtered_lines)
    return code_string


def get_heuristic_name(module, possible_names: list[str]) -> str:
    """
    Find the first function name in `possible_names` that exists in the given module.
    If none of them exist, raise a clear error listing available functions.
    """
    for func_name in possible_names:
        if hasattr(module, func_name):
            func = getattr(module, func_name)
            if inspect.isfunction(func):
                return func_name

    # If nothing is found, raise an error instead of returning None
    available_funcs = [
        name for name in dir(module)
        if not name.startswith("_") and inspect.isfunction(getattr(module, name))
    ]
    raise ValueError(
        f"None of the candidate names {possible_names} were found in module {module.__name__}.\n"
        f"Available functions in the module: {available_funcs}"
    )