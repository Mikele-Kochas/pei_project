# GEMINI.md — Kontekst projektu dla Antigravity

> Ten plik opisuje, nad czym pracuję, jak wygląda architektura i jakich zasad
> się trzymać. Czytaj go jako źródło prawdy o projekcie przed każdą zmianą.

---

## 1. O co chodzi w skrócie

Buduję **demo Asystenta AI w architekturze RAG** (Retrieval-Augmented Generation)
dla **Platformy Edukacyjno-Informacyjnej (PEI)** sektora ochrony zdrowia w Polsce.
To komponent **KA-07** z OPZ, kierowany do Ministerstwa Zdrowia / Centrum e-Zdrowia.

Cel: użytkownik dostaje link, rozmawia z chatbotem o dokumentach z bazy wiedzy,
dostaje odpowiedzi **z cytowaniami źródeł**, może **pobrać log interakcji jako plik**
i przekazać feedback. Wszystko po polsku.

To **demo, nie produkcja**. Priorytetem jest: działa, jest sensownie zbudowane,
da się pokazać. Optymalizacja latencji, HA/DR, skalowanie — później.

---

## 2. Bieżący etap i zakres (WAŻNE — czytaj najpierw)

Na tym etapie budujemy **minimalną wersję działającą wyłącznie lokalnie**,
**z jednym wyjątkiem: model LLM jest hostowany zdalnie na RunPodzie.**

Co to znaczy konkretnie:

- Qdrant, serwis embeddingów, API i frontend → **lokalnie** (docker-compose).
- LLM (Bielik) → **zdalnie na RunPodzie**, API łączy się z nim po HTTP przez
  zmienną środowiskową z adresem endpointu.
- **Bez PostgreSQL.** Audyt interakcji zapisujemy do **pliku JSONL**,
  pobieralnego z poziomu interfejsu.

Nie buduj teraz: integracji z Moodle/MZ/CeZ/NFZ/ePUAP, klastrowania, HA/DR,
obsługi wielu jednoczesnych użytkowników produkcyjnie, mechanizmów autoryzacji
ponad to, co potrzebne do demo.

---

## 3. Architektura (etap lokalny)

```
Przeglądarka
    │
    ▼
Frontend (lokalnie)  ──REST──►  API / Service AI (FastAPI, lokalnie)
                                      │
                 ┌────────────────────┼─────────────────────┐
                 ▼                    ▼                      ▼
        Embedding (BGE-M3,      Qdrant (lokalnie,      LLM (Bielik)
        lokalnie, CPU)          vector DB)             ZDALNIE na RunPod
                                                       (HTTP, env var)
                 │
                 ▼
        Plik audytu JSONL (lokalnie, na dysku)
        → pobieralny endpointem z UI
```

Przepływ zapytania (RAG):
1. Walidacja i sanityzacja `query`.
2. Embedding zapytania przez lokalny BGE-M3 → wektor 1024-dim.
3. Retrieval z Qdrant (top_k, domyślnie 5; próg score 0.5 — poniżej → „nie wiem").
4. Budowa kontekstu: system prompt + reguły cytowania + fragmenty + zapytanie.
5. Wywołanie LLM na RunPodzie (Bielik-11B-v3.0-Instruct).
6. Postprocessing: parsing markerów cytowań `[1]`, `[2]`… i mapowanie na źródła.
7. Zapis interakcji do pliku JSONL.
8. Zwrócenie strukturalnej odpowiedzi (answer + sources + metrics).

---

## 4. Stos technologiczny

| Warstwa | Technologia | Uwagi |
|---------|-------------|-------|
| LLM | Bielik-11B-v3.0-Instruct | **na RunPodzie**, region EU; endpoint przez env var |
| Embedding | BAAI/bge-m3 (1024-dim, cosine) | lokalnie, CPU; **musi się zgadzać z tym, czym zaseedowano Qdrant** |
| Vector DB | Qdrant 1.12+ | lokalnie, docker; kolekcja `pei_knowledge_base` |
| Orchestrator/API | FastAPI (Python 3.12) | lokalnie |
| Audyt | plik JSONL na dysku | **zamiast PostgreSQL**; append-only |
| Frontend | minimalny web UI | jeden ekran czatu wystarczy na ten etap |
| Konteneryzacja | Docker + docker-compose | qdrant + embedding + api (+ frontend) |

LLM na RunPodzie wystawiamy najlepiej jako **endpoint zgodny z OpenAI API**
(np. vLLM) albo Ollama — API łączy się przez zmienne środowiskowe, bez
hardkodowania adresu.

---

## 5. Wymagania funkcjonalne do pokrycia (OPZ)

Demo ma w sposób widoczny realizować poniższe. Trzymaj się tego przy projektowaniu:

- **WF-321 — Mechanizm RAG:** embedding → retrieval → kontekst → LLM → odpowiedź;
  ślad pipeline'u widoczny w odpowiedzi/logach.
- **WF-322 — Przeszukiwanie repozytorium:** UI pokazuje listę przeszukanych źródeł
  dla każdego zapytania; score similarity dostępny w trybie deweloperskim.
- **WF-323 — Odpowiedzi kontekstowe:** odpowiedzi **wyłącznie** z pobranego kontekstu;
  mechanizm „nie wiem" przy braku trafień (zapytanie spoza zakresu → odmowa).
- **WF-324 — Cytowanie źródeł:** każdy fakt opatrzony `[1]`, `[2]`…; pod odpowiedzią
  lista źródeł (tytuł, fragment, sekcja/strona, link).
- **WF-326 — Aktualizacja w czasie rzeczywistym:** możliwość dodania dokumentu
  i natychmiastowej widoczności w odpowiedziach (na etapie minimalnym — opcjonalne,
  ale architektura ma to umożliwiać).
- **WF-327 — Język polski:** pytania, dokumenty, odpowiedzi i UI po polsku.
- **WF-328 — Audyt interakcji:** każde zapytanie zapisane (user_id, query, response,
  sources, model, tokeny, latencja, timestamp) — u nas do **pliku JSONL**.

---

## 6. Dane (baza wiedzy)

- Plik **`seed_data.json`** — 20 dokumentów, 48 chunków, 5 kategorii
  (regulacje, finanse, operacyjne, kryzysowe, hr). Treści po polsku, z sektora
  ochrony zdrowia (akty prawne, wytyczne, procedury — sparafrazowane).
- Ładowanie do Qdrant skryptem **`scripts/seed.py`**: generuje embeddingi BGE-M3
  i upsertuje punkty z metadanymi (doc_id, doc_title, doc_type, category,
  publisher, publication_date, section, page, tags, source_url, text).
- Kolekcja Qdrant: `pei_knowledge_base`, wektory 1024-dim, distance cosine,
  indeksy payloadu po doc_id / doc_type / category / publisher / language / tags /
  publication_date.

**Uwaga:** model embeddingów w API **musi być ten sam** (BGE-M3, 1024-dim),
co użyty w seedowaniu — inaczej retrieval przestaje działać poprawnie.

---

## 7. API — kontrakt

- `POST /chat` — wejście: `{query, session_id, user_id, filters?, top_k?, language?}`;
  wyjście: `{interaction_uid, answer, sources[], model, metrics, transparency_notice}`.
  Przy braku trafień: `answer` = komunikat „nie znajduję w bazie…", `sources: []`.
- `GET /admin/audit/download` — zwraca plik JSONL z logami interakcji do pobrania.
- `GET /health` — status zależności (embedding, Qdrant, LLM/RunPod).
- `POST /admin/ingest` — (opcjonalne na tym etapie) dodanie dokumentu do bazy.

Format źródła w odpowiedzi: `{ref, doc_id, doc_title, section, page, score, snippet, url}`.

---

## 8. Audyt — model plikowy (zastępuje PostgreSQL)

- Zapis do **JSONL** (jedna linia = jedna interakcja, append-only).
- Pola na wpis: `interaction_uid, user_id, session_id, query, response, sources,
  model_name, tokens_prompt, tokens_completion, latency_ms, created_at`.
- Zachowaj pole `audit_hash` = SHA-256 z `query || response || sources || created_at`
  (narracja „tamper-evident" z OPZ). Opcjonalnie hash-chain: każdy wpis trzyma hash
  poprzedniego — wtedy plik jest weryfikowalnie niemodyfikowalny bez bazy.
- Plik leży na dysku (np. `./data/audit/interactions.jsonl`) i jest serwowany
  endpointem do pobrania.

---

## 9. Zasady działania asystenta (system prompt)

- Odpowiadaj **wyłącznie po polsku**.
- Każdy fakt **musi** mieć cytowanie `[N]` wskazujące na fragment źródłowy.
- **Nie wymyślaj.** Brak odpowiedzi w źródłach → „Nie znajduję w dostępnej bazie
  wiedzy informacji pozwalających odpowiedzieć na to pytanie."
- Odpowiedzi zwięzłe (max ~300 słów), dla kadry zarządzającej.
- Brak porad medycznych; brak opinii politycznych; neutralność.
- Parametry generacji startowe: `temperature=0.2`, `top_p=0.9`.

UI musi mieć **stały baner transparentności AI** (wymóg AI Act): informacja,
że to AI, jaki model, że odpowiedzi mogą zawierać błędy i że interakcje są logowane.

---

## 10. Konfiguracja (zmienne środowiskowe)

Wszystkie sekrety w `.env` (nie w repo). Przykładowy zestaw:

```
LLM_BASE_URL=https://<endpoint-runpod>      # endpoint LLM na RunPodzie
LLM_API_KEY=<klucz-jesli-wymagany>
LLM_MODEL=bielik-11b-v3.0-instruct
EMBEDDING_URL=http://localhost:8081         # lokalny serwis BGE-M3
QDRANT_URL=http://localhost:6333
AUDIT_LOG_PATH=./data/audit/interactions.jsonl
```

---

## 11. Uruchomienie lokalne (docelowy przepływ)

```bash
# 1. Usługi lokalne (bez LLM)
docker compose up -d qdrant embedding

# 2. Upewnij się, że pod LLM na RunPodzie działa i ustaw LLM_BASE_URL w .env

# 3. Załadowanie bazy wiedzy do Qdrant
python scripts/seed.py --data ./seed_data.json \
    --qdrant-url http://localhost:6333 \
    --embedding-url http://localhost:8081

# 4. API
uvicorn app.main:app --reload --port 8000

# 5. Test
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"query":"Jakie wymogi musi spełniać podmiot leczniczy?","session_id":"test","user_id":"demo"}'
```

---

## 12. Czego NIE robić (pułapki)

- **Nie dodawaj z powrotem PostgreSQL** ani innej bazy SQL — audyt to plik JSONL.
- **Nie zmieniaj modelu embeddingów** na inny niż BGE-M3 — wektory w Qdrant
  są pod niego zaseedowane.
- **Nie hostuj LLM lokalnie** na tym etapie — Bielik jest na RunPodzie, łączymy się
  przez env var.
- **Nie wstawiaj sekretów** (klucze, hasła, endpointy z tokenami) do repozytorium.
- **Nie pozwól modelowi odpowiadać spoza kontekstu** — fallback „nie wiem" jest
  twardym wymaganiem (WF-323).
- Nie komplikuj frontendu — na ten etap wystarczy jeden ekran czatu + lista źródeł
  + przycisk pobrania logu.

---

## 13. Definicja „gotowe" na ten etap

1. `POST /chat` zwraca poprawne odpowiedzi po polsku z cytowaniami `[N]` i listą źródeł.
2. Zapytanie spoza zakresu bazy → odpowiedź odmowna („nie wiem").
3. Każda interakcja trafia do pliku JSONL.
4. Plik logów da się pobrać z poziomu UI.
5. UI ma baner transparentności AI.
6. Całość (poza LLM) startuje lokalnie; LLM odpowiada z RunPoda.