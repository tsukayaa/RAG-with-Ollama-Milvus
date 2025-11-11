import ollama

response = ollama.chat(model='qwen2.5:3b-instruct', messages=[
    {'role': 'user', 'content': 'What are you?'}
])

print(response['message']['content'])
