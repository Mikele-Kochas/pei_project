import os
import json
import time
import urllib.request
import urllib.error

def load_env():
    env_vars = {}
    env_path = ".env"
    if os.path.exists(env_path):
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    parts = line.split("=", 1)
                    if len(parts) == 2:
                        env_vars[parts[0].strip()] = parts[1].strip()
    return env_vars

def main():
    env = load_env()
    api_key = env.get("RUNPOD_API_KEY")
    
    if not api_key:
        print("Błąd: RUNPOD_API_KEY nie został znaleziony w pliku .env")
        return
    
    endpoint_id = "nw4vw8pt5700cs"
    run_url = f"https://api.runpod.ai/v2/{endpoint_id}/run"
    status_url_template = f"https://api.runpod.ai/v2/{endpoint_id}/status/{{job_id}}"
    
    # Prompt testowy po polsku w formacie ChatML dla Bielika
    prompt = (
        "<|im_start|>system\n"
        "Jesteś pomocnym asystentem AI dla Platformy Edukacyjno-Informacyjnej (PEI) ochrony zdrowia.\n"
        "<|im_end|>\n"
        "<|im_start|>user\n"
        "Napisz krótkie (jedno zdanie) powitanie jako asystent AI dla sektora ochrony zdrowia.\n"
        "<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    
    # payload wejściowy dla Bielika / vLLM
    payload = {
        "input": {
            "prompt": prompt,
            "max_tokens": 150,
            "temperature": 0.2,
            "top_p": 0.9,
            "stop": ["<|im_end|>", "<|im_start|>"]
        }
    }
    
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}"
    }
    
    print(f"Wysyłanie zapytania do RunPod (Endpoint: {endpoint_id})...")
    print(f"Prompt: {prompt}")
    
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(run_url, data=data, headers=headers, method="POST")
    
    try:
        with urllib.request.urlopen(req) as response:
            resp_data = json.loads(response.read().decode("utf-8"))
            job_id = resp_data.get("id")
            status = resp_data.get("status")
            print(f"Utworzono zadanie. ID: {job_id}, Status początkowy: {status}")
    except urllib.error.HTTPError as e:
        print(f"Błąd HTTP podczas inicjalizacji zadania: {e.code} - {e.read().decode('utf-8')}")
        return
    except Exception as e:
        print(f"Nieoczekiwany błąd: {e}")
        return

    if not job_id:
        print("Nie udało się pobrać ID zadania. Odpowiedź:", resp_data)
        return

    # Odpytywanie o status
    print("Oczekiwanie na wynik (odpytywanie co 2 sekundy)...")
    status_url = status_url_template.format(job_id=job_id)
    
    while True:
        status_req = urllib.request.Request(status_url, headers=headers, method="GET")
        try:
            with urllib.request.urlopen(status_req) as response:
                status_resp = json.loads(response.read().decode("utf-8"))
                current_status = status_resp.get("status")
                print(f"Status zadania: {current_status}")
                
                if current_status == "COMPLETED":
                    print("\n--- Otrzymano odpowiedź z modelu Bielik ---")
                    # Struktura odpowiedzi zależy od tego, jak skonfigurowany jest handler w RunPod
                    output = status_resp.get("output")
                    if isinstance(output, dict):
                        print(json.dumps(output, indent=2, ensure_ascii=False))
                    elif isinstance(output, list):
                        for idx, item in enumerate(output):
                            print(f"Element {idx}: {item}")
                    else:
                        print(output)
                    break
                elif current_status in ["FAILED", "CANCELLED"]:
                    print(f"\nZadanie zakończyło się błędem: {status_resp}")
                    break
        except urllib.error.HTTPError as e:
            print(f"Błąd HTTP podczas sprawdzania statusu: {e.code} - {e.read().decode('utf-8')}")
            break
        except Exception as e:
            print(f"Nieoczekiwany błąd podczas sprawdzania statusu: {e}")
            break
            
        time.sleep(2)

if __name__ == "__main__":
    main()
