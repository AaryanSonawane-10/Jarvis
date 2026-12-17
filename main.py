import ollama

MODEL = "llama3.2:3b"
SYSTEM_PROMPT = "You are Jarvis, a concise, witty assistant. Keep answers short."


def main():
    # The history lives outside the loop so it survives between turns.
    history = [{"role": "system", "content": SYSTEM_PROMPT}]
    print("Jarvis online. Type 'exit' to quit.")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit"):
            print("Goodbye.")
            break

        history.append({"role": "user", "content": user_input})

        print("Jarvis: ", end="", flush=True)
        reply = ""
        try:
            # stream=True yields the answer in small pieces as it is generated
            for chunk in ollama.chat(model=MODEL, messages=history, stream=True):
                piece = chunk["message"]["content"]
                print(piece, end="", flush=True)
                reply += piece
        except (ConnectionError, ollama.ResponseError) as e:
            print(f"\n[Error talking to Ollama: {e}]")
            history.pop()  # drop the user message so history stays consistent
            continue

        print()
        history.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    main()