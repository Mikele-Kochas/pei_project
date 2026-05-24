// State variables
const sessionId = "session_" + Math.random().toString(36).substring(2, 11);
const userId = "user_demo";
let devMode = false;
let currentSources = [];

// DOM Elements
const chatMessages = document.getElementById("chatMessages");
const chatForm = document.getElementById("chatForm");
const userInput = document.getElementById("userInput");
const sendBtn = document.getElementById("sendBtn");
const devModeToggle = document.getElementById("devModeToggle");
const downloadAuditBtn = document.getElementById("downloadAuditBtn");
const transparencyBanner = document.getElementById("transparencyBanner");

// Metrics Elements
const devMetricsCard = document.getElementById("devMetricsCard");
const metricTotalTime = document.getElementById("metricTotalTime");
const metricRetrievalTime = document.getElementById("metricRetrievalTime");
const metricLlmTime = document.getElementById("metricLlmTime");
const metricPromptTokens = document.getElementById("metricPromptTokens");
const metricCompletionTokens = document.getElementById("metricCompletionTokens");
const metricModelName = document.getElementById("metricModelName");

// Sources Elements
const sourcesList = document.getElementById("sourcesList");

// Base API URL
const API_URL = window.location.origin;

// Initialize
document.addEventListener("DOMContentLoaded", () => {
    // Sync Dev Mode toggle
    devModeToggle.addEventListener("change", (e) => {
        devMode = e.target.checked;
        if (devMode) {
            devMetricsCard.classList.remove("hidden");
            document.querySelectorAll(".source-score-badge").forEach(el => el.classList.remove("hidden"));
        } else {
            devMetricsCard.classList.add("hidden");
            document.querySelectorAll(".source-score-badge").forEach(el => el.classList.add("hidden"));
        }
    });

    // Handle form submit
    chatForm.addEventListener("submit", handleChatSubmit);

    // Handle download audit button
    downloadAuditBtn.addEventListener("click", downloadAudit);
});

// Close transparency banner
window.closeBanner = () => {
    transparencyBanner.style.animation = "slideDown 0.3s ease-in reverse";
    setTimeout(() => {
        transparencyBanner.classList.add("hidden");
    }, 300);
};

// Download audit file
async function downloadAudit() {
    try {
        window.open(`${API_URL}/admin/audit/download`, "_blank");
    } catch (error) {
        console.error("Error downloading audit log:", error);
        alert("Nie udało się pobrać pliku audytu.");
    }
}

// Format time
function getFormattedTime() {
    const now = new Date();
    const hrs = String(now.getHours()).padStart(2, '0');
    const mins = String(now.getMinutes()).padStart(2, '0');
    return `${hrs}:${mins}`;
}

// Add message bubble to chat
function addMessageBubble(sender, text, isError = false) {
    const messageDiv = document.createElement("div");
    messageDiv.classList.add("message", `${sender}-message`, "message-fade-in");
    
    const avatarIcon = sender === "user" ? "fa-user" : "fa-robot";
    const formattedTime = getFormattedTime();
    
    // Parse citation markers [N] in text for assistant messages
    let parsedText = text;
    if (sender === "assistant" && !isError) {
        // Regex to match [N] where N is digits
        parsedText = text.replace(/\[(\d+)\]/g, (match, num) => {
            return `<span class="citation" onclick="highlightSource(${num})">${num}</span>`;
        });
        // Simple linebreaks to paragraph
        parsedText = parsedText.split("\n").map(para => para.trim() ? `<p>${para}</p>` : "").join("");
    } else {
        parsedText = `<p>${text}</p>`;
    }

    messageDiv.innerHTML = `
        <div class="message-avatar">
            <i class="fa-solid ${avatarIcon}"></i>
        </div>
        <div class="message-bubble-wrapper">
            <div class="message-bubble">
                ${parsedText}
            </div>
            <div class="message-time">${formattedTime}</div>
        </div>
    `;
    
    chatMessages.appendChild(messageDiv);
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

// Show/Hide typing indicator
let typingIndicator = null;
function showTypingIndicator() {
    if (typingIndicator) return;
    
    typingIndicator = document.createElement("div");
    typingIndicator.classList.add("message", "assistant-message", "message-fade-in");
    
    typingIndicator.innerHTML = `
        <div class="message-avatar">
            <i class="fa-solid fa-robot"></i>
        </div>
        <div class="message-bubble-wrapper">
            <div class="message-bubble">
                <div class="typing-indicator">
                    <span class="typing-dot"></span>
                    <span class="typing-dot"></span>
                    <span class="typing-dot"></span>
                </div>
            </div>
        </div>
    `;
    
    chatMessages.appendChild(typingIndicator);
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

function hideTypingIndicator() {
    if (typingIndicator) {
        typingIndicator.remove();
        typingIndicator = null;
    }
}

// Form submit handler
async function handleChatSubmit(e) {
    e.preventDefault();
    
    const query = userInput.value.trim();
    if (!query) return;
    
    // Add user bubble
    addMessageBubble("user", query);
    userInput.value = "";
    userInput.disabled = true;
    sendBtn.disabled = true;
    
    // Show typing
    showTypingIndicator();
    
    try {
        const response = await fetch(`${API_URL}/chat`, {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                query: query,
                session_id: sessionId,
                user_id: userId,
                top_k: 5
            })
        });
        
        hideTypingIndicator();
        
        if (!response.ok) {
            const errData = await response.json();
            throw new Error(errData.detail || "Błąd serwera");
        }
        
        const data = await response.json();
        
        // Add assistant bubble
        addMessageBubble("assistant", data.answer);
        
        // Update state
        currentSources = data.sources;
        
        // Update UI
        updateMetrics(data.metrics, data.model);
        updateSourcesList(data.sources, data.answer);
        
    } catch (error) {
        hideTypingIndicator();
        console.error("Chat error:", error);
        addMessageBubble("assistant", `Przepraszam, wystąpił błąd: ${error.message}. Upewnij się, że serwer API jest uruchomiony na porcie 8000.`, true);
    } finally {
        userInput.disabled = false;
        sendBtn.disabled = false;
        userInput.focus();
    }
}

// Update metrics UI
function updateMetrics(metrics, model) {
    metricTotalTime.innerText = `${metrics.latency_ms} ms`;
    metricRetrievalTime.innerText = `${metrics.retrieval_time_ms} ms`;
    metricLlmTime.innerText = `${metrics.llm_time_ms} ms`;
    metricPromptTokens.innerText = metrics.tokens_prompt || 0;
    metricCompletionTokens.innerText = metrics.tokens_completion || 0;
    metricModelName.innerText = model;
}

// Update sources UI list
function updateSourcesList(sources, answer = "") {
    if (!sources || sources.length === 0) {
        sourcesList.innerHTML = `
            <div class="no-sources-message">
                <i class="fa-solid fa-circle-exclamation"></i>
                <p>Brak cytowanych dokumentów w bazie wiedzy dla tej odpowiedzi.</p>
            </div>
        `;
        return;
    }
    
    sourcesList.innerHTML = "";
    
    // Split into cited and uncited based on presence of [ref] in answer
    const citedSources = [];
    const uncitedSources = [];
    
    sources.forEach(source => {
        const isCited = answer.includes(`[${source.ref}]`);
        if (isCited) {
            citedSources.push(source);
        } else {
            uncitedSources.push(source);
        }
    });
    
    // Helper to create card element
    const createCardElement = (source, isCited = true) => {
        const scorePercentage = Math.round(source.score * 100);
        const card = document.createElement("div");
        card.classList.add("source-card");
        if (!isCited) {
            card.classList.add("uncited");
        }
        card.id = `source-card-${source.ref}`;
        
        let metaHtml = `<span>Kategoria: ${source.category}</span>`;
        if (source.section) metaHtml += `<span>Sekcja: ${source.section}</span>`;
        if (source.page) metaHtml += `<span>Strona: ${source.page}</span>`;
        
        card.innerHTML = `
            <div class="source-card-header">
                <span class="source-ref">${source.ref}</span>
                <span class="source-title">${source.doc_title}</span>
                ${!isCited ? `<span class="uncited-badge"><i class="fa-solid fa-eye-slash"></i> Niezacytowany</span>` : ''}
                <span class="source-score-badge ${devMode ? '' : 'hidden'}">${scorePercentage}%</span>
            </div>
            <div class="source-meta">
                ${metaHtml}
            </div>
            <div class="source-snippet">${source.snippet}</div>
            ${source.url ? `<a href="${source.url}" target="_blank" class="source-link"><i class="fa-solid fa-external-link"></i> Otwórz dokument źródłowy</a>` : ''}
        `;
        
        card.addEventListener("click", (e) => {
            // Prevent expanding if clicking the link
            if (e.target.tagName !== 'A') {
                card.classList.toggle("expanded");
            }
        });
        
        return card;
    };
    
    // Render Cited Sources
    if (citedSources.length > 0) {
        const citedHeader = document.createElement("div");
        citedHeader.classList.add("sources-section-title");
        citedHeader.innerHTML = `<i class="fa-solid fa-bookmark"></i> Zacytowane w odpowiedzi (${citedSources.length})`;
        sourcesList.appendChild(citedHeader);
        
        citedSources.forEach(source => {
            sourcesList.appendChild(createCardElement(source, true));
        });
    } else {
        const noCitedMsg = document.createElement("div");
        noCitedMsg.classList.add("no-sources-message");
        noCitedMsg.innerHTML = `
            <i class="fa-solid fa-circle-question"></i>
            <p>Model nie zacytował bezpośrednio żadnego fragmentu w wygenerowanej odpowiedzi.</p>
        `;
        sourcesList.appendChild(noCitedMsg);
    }
    
    // Render Uncited Sources (Collapsible Accordion)
    if (uncitedSources.length > 0) {
        const accordionContainer = document.createElement("div");
        accordionContainer.classList.add("uncited-accordion");
        
        const accordionHeader = document.createElement("button");
        accordionHeader.classList.add("uncited-accordion-btn");
        accordionHeader.innerHTML = `
            <span><i class="fa-solid fa-folder-open"></i> Pozostałe pobrane fragmenty (${uncitedSources.length})</span>
            <i class="fa-solid fa-chevron-down accordion-icon"></i>
        `;
        
        const accordionContent = document.createElement("div");
        accordionContent.classList.add("uncited-accordion-content", "hidden");
        
        uncitedSources.forEach(source => {
            accordionContent.appendChild(createCardElement(source, false));
        });
        
        accordionHeader.addEventListener("click", () => {
            const isHidden = accordionContent.classList.contains("hidden");
            if (isHidden) {
                accordionContent.classList.remove("hidden");
                accordionHeader.classList.add("active");
            } else {
                accordionContent.classList.add("hidden");
                accordionHeader.classList.remove("active");
            }
        });
        
        accordionContainer.appendChild(accordionHeader);
        accordionContainer.appendChild(accordionContent);
        sourcesList.appendChild(accordionContainer);
    }
}

// Scroll to source card and highlight it
window.highlightSource = (ref) => {
    const card = document.getElementById(`source-card-${ref}`);
    if (card) {
        // Scroll container to card
        card.scrollIntoView({ behavior: "smooth", block: "nearest" });
        
        // Toggle highlight class for a visual flash
        card.classList.add("highlighted");
        setTimeout(() => {
            card.classList.remove("highlighted");
        }, 2000);
    }
};
