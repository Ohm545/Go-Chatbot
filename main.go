package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"time"

	"github.com/google/generative-ai-go/genai"
	"google.golang.org/api/option"
)

// Config structure
type Config struct {
	GoogleGenAIApiKey string `json:"google_genai_api_key"`
	ElevenLabsApiKey  string `json:"eleven_labs_api_key"`
	ElevenVoiceID     string `json:"eleven_voice_id"`
	Port              string `json:"port"`
}

// Response structure
type AudioChatResponse struct {
	Reply     string `json:"reply"`
	AudioPath string `json:"audioPath"`
	Error     string `json:"error,omitempty"`
}

// ElevenLabs request structure
type ElevenLabsRequest struct {
	Text          string                 `json:"text"`
	VoiceSettings map[string]interface{} `json:"voice_settings"`
	Language      string                 `json:"language"`
}

// Global config variable
var config Config

func main() {
	// Load configuration
	err := loadConfig("config.json")
	if err != nil {
		fmt.Printf("Failed to load config: %v\n", err)
		os.Exit(1)
	}

	// Validate required API keys
	if config.GoogleGenAIApiKey == "" || config.GoogleGenAIApiKey == "your_google_ai_api_key_here" {
		fmt.Println("ERROR: Please set your Google GenAI API key in config.json")
		os.Exit(1)
	}

	if config.ElevenLabsApiKey == "" || config.ElevenLabsApiKey == "your_eleven_labs_api_key_here" {
		fmt.Println("ERROR: Please set your ElevenLabs API key in config.json")
		os.Exit(1)
	}

	// Create static directories
	os.MkdirAll("./public", 0755)
	os.MkdirAll("./public/audio", 0755)
	
	// Serve static files
	fs := http.FileServer(http.Dir("./public"))
	http.Handle("/", fs)
	http.Handle("/audio/", http.StripPrefix("/audio/", http.FileServer(http.Dir("./public/audio"))))

	// API routes
	http.HandleFunc("/api/audio-chat", handleAudioChat)
	http.HandleFunc("/health", healthCheck)

	fmt.Println("Starting Audio Chat Server...")
	fmt.Printf("Server will be available at: http://localhost:%s\n", config.Port)
	fmt.Println("Static files served from: ./public")
	fmt.Println("Configuration loaded successfully!")

	// Start server
	port := ":" + config.Port
	if err := http.ListenAndServe(port, nil); err != nil {
		fmt.Printf("Failed to start server: %v\n", err)
		os.Exit(1)
	}
}

func loadConfig(filename string) error {
	file, err := os.Open(filename)
	if err != nil {
		return fmt.Errorf("failed to open config file: %w", err)
	}
	defer file.Close()

	decoder := json.NewDecoder(file)
	err = decoder.Decode(&config)
	if err != nil {
		return fmt.Errorf("failed to decode config file: %w", err)
	}

	// Set default port if not specified
	if config.Port == "" {
		config.Port = "8000"
	}

	return nil
}

func healthCheck(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]string{"status": "ok"})
}

func handleAudioChat(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
		return
	}

	// Parse multipart form
	err := r.ParseMultipartForm(10 << 20) // 10 MB max
	if err != nil {
		sendErrorResponse(w, "Failed to parse form: "+err.Error())
		return
	}

	// Get audio file
	file, header, err := r.FormFile("audio")
	if err != nil {
		sendErrorResponse(w, "No audio file uploaded: "+err.Error())
		return
	}
	defer file.Close()

	fmt.Printf("Processing audio file: %s\n", header.Filename)

	// Read file content
	fileContent, err := io.ReadAll(file)
	if err != nil {
		sendErrorResponse(w, "Failed to read file: "+err.Error())
		return
	}

	// Check if audio file has content
	if len(fileContent) < 1024 { // Less than 1KB
		sendErrorResponse(w, "Audio file is too small or empty. Please record for at least 3 seconds.")
		return
	}

	// Save temporary file
	tempDir := os.TempDir()
	tempFilePath := filepath.Join(tempDir, fmt.Sprintf("audio_%d%s", time.Now().UnixNano(), filepath.Ext(header.Filename)))
	
	err = os.WriteFile(tempFilePath, fileContent, 0644)
	if err != nil {
		sendErrorResponse(w, "Failed to save temp file: "+err.Error())
		return
	}
	defer os.Remove(tempFilePath)

	// 1. First transcribe the audio
	transcribedText, langCode, err := transcribeAudio(tempFilePath, header.Header.Get("Content-Type"))
	if err != nil {
		fmt.Printf("Transcription failed: %v\n", err)
		
		// Check if it's a "no speech detected" error
		if strings.Contains(err.Error(), "No speech detected") {
			sendErrorResponse(w, "No speech was detected in your recording. Please speak clearly and try again.")
			return
		}
		
		sendErrorResponse(w, "Transcription failed: "+err.Error())
		return
	}

	fmt.Printf("Transcribed text: %s (language: %s)\n", transcribedText, langCode)

	// 2. Generate AI response based on the transcription
	replyText, err := generateAIResponse(transcribedText, langCode)
	if err != nil {
		fmt.Printf("AI response generation failed: %v\n", err)
		sendErrorResponse(w, "AI response generation failed: "+err.Error())
		return
	}

	fmt.Printf("AI response: %s\n", replyText)

	// 3. Generate speech with ElevenLabs
	speechBuffer, err := generateSpeechWithElevenLabs(replyText, langCode)
	if err != nil {
		fmt.Printf("ElevenLabs speech generation failed: %v\n", err)
		sendErrorResponse(w, "Speech generation failed: "+err.Error())
		return
	}

	// 4. Save audio file
	audioFileName := fmt.Sprintf("reply_%d.mp3", time.Now().UnixNano())
	audioPath := filepath.Join("./public/audio", audioFileName)
	
	err = os.WriteFile(audioPath, speechBuffer, 0644)
	if err != nil {
		sendErrorResponse(w, "Failed to save audio file: "+err.Error())
		return
	}

	// Return response
	response := AudioChatResponse{
		Reply:     replyText,
		AudioPath: fmt.Sprintf("/audio/%s", audioFileName),
	}

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(response)
}

func sendErrorResponse(w http.ResponseWriter, errorMsg string) {
	response := AudioChatResponse{
		Error: errorMsg,
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusBadRequest)
	json.NewEncoder(w).Encode(response)
}

func transcribeAudio(filePath, mimeType string) (string, string, error) {
	// Use API key from config
	apiKey := config.GoogleGenAIApiKey
	if apiKey == "" {
		return "", "", fmt.Errorf("Google GenAI API key not found in config")
	}

	// Initialize Gemini client
	client, err := genai.NewClient(context.Background(), option.WithAPIKey(apiKey))
	if err != nil {
		return "", "", fmt.Errorf("failed to create Gemini client: %w", err)
	}
	defer client.Close()

	// Read file content
	fileContent, err := os.ReadFile(filePath)
	if err != nil {
		return "", "", fmt.Errorf("failed to read file: %w", err)
	}

	// Use a model that's good for audio transcription
	model := client.GenerativeModel("gemini-2.5-pro")

	// Prompt specifically for transcription only
	transcriptionPrompt := `
	Please transcribe this audio file accurately. 
	1. Listen carefully and transcribe any speech you hear
	2. Determine the language spoken
	3. If you detect speech, output the transcription followed by the language code in square brackets (e.g., [en])
	4. If NO speech is detected, respond with exactly: "No speech detected [zxx]"
	
	Be sensitive to detect even faint or unclear speech.
	`

	// Generate content with file data
	resp, err := model.GenerateContent(context.Background(),
		genai.Text(transcriptionPrompt),
		genai.Blob{
			MIMEType: mimeType,
			Data:     fileContent,
		},
	)
	if err != nil {
		return "", "", fmt.Errorf("failed to generate content: %w", err)
	}

	// Extract response text
	var responseText string
	if len(resp.Candidates) > 0 && len(resp.Candidates[0].Content.Parts) > 0 {
		if textPart, ok := resp.Candidates[0].Content.Parts[0].(genai.Text); ok {
			responseText = string(textPart)
		}
	}

	if responseText == "" {
		return "", "", fmt.Errorf("No response from Gemini for transcription")
	}

	// Check if no speech was detected
	if strings.Contains(strings.ToLower(responseText), "no speech detected") {
		return "", "", fmt.Errorf("No speech detected")
	}

	// Extract language code and clean up the transcription
	langCode := "en" // default
	re := regexp.MustCompile(`\[([a-z]{2})\]$`)
	if matches := re.FindStringSubmatch(responseText); len(matches) > 1 {
		langCode = matches[1]
		responseText = re.ReplaceAllString(responseText, "")
	}

	// Clean up the transcription text
	transcribedText := strings.TrimSpace(responseText)
	
	return transcribedText, langCode, nil
}

func generateAIResponse(userMessage, langCode string) (string, error) {
	// Use API key from config
	apiKey := config.GoogleGenAIApiKey
	if apiKey == "" {
		return "", fmt.Errorf("Google GenAI API key not found in config")
	}

	// Initialize Gemini client
	client, err := genai.NewClient(context.Background(), option.WithAPIKey(apiKey))
	if err != nil {
		return "", fmt.Errorf("failed to create Gemini client: %w", err)
	}
	defer client.Close()

	// Use a model for conversation
	model := client.GenerativeModel("gemini-pro")
	
	// Set up the conversation with system prompt
	systemPrompt := `
	You are a helpful AI assistant. Respond to the user's message in a friendly, helpful manner.
	Always respond in the same language as the user's message.
	Keep your responses concise and conversational.
	`

	// Generate AI response
	resp, err := model.GenerateContent(context.Background(),
		genai.Text(systemPrompt),
		genai.Text(fmt.Sprintf("User message: %s", userMessage)),
	)
	if err != nil {
		return "", fmt.Errorf("failed to generate AI response: %w", err)
	}

	// Extract response text
	var replyText string
	if len(resp.Candidates) > 0 && len(resp.Candidates[0].Content.Parts) > 0 {
		if textPart, ok := resp.Candidates[0].Content.Parts[0].(genai.Text); ok {
			replyText = string(textPart)
		}
	}

	if replyText == "" {
		return "I'm here to help! How can I assist you today?", nil
	}

	return strings.TrimSpace(replyText), nil
}

func generateSpeechWithElevenLabs(text, langCode string) ([]byte, error) {
	// Use API key from config
	apiKey := config.ElevenLabsApiKey
	voiceID := config.ElevenVoiceID

	if apiKey == "" {
		return nil, fmt.Errorf("ElevenLabs API key not found in config")
	}

	if voiceID == "" {
		voiceID = "iWNf11sz1GrUE4ppxTOL" // default voice ID
	}

	// Prepare request body
	requestBody := ElevenLabsRequest{
		Text: text,
		VoiceSettings: map[string]interface{}{
			"stability":        0.5,
			"similarity_boost": 0.75,
		},
		Language: langCode,
	}

	jsonBody, err := json.Marshal(requestBody)
	if err != nil {
		return nil, fmt.Errorf("failed to marshal request body: %w", err)
	}

	// Make request to ElevenLabs API
	url := fmt.Sprintf("https://api.elevenlabs.io/v1/text-to-speech/%s", voiceID)
	req, err := http.NewRequest("POST", url, bytes.NewBuffer(jsonBody))
	if err != nil {
		return nil, fmt.Errorf("failed to create request: %w", err)
	}

	req.Header.Set("xi-api-key", apiKey)
	req.Header.Set("Content-Type", "application/json")

	client := &http.Client{Timeout: 30 * time.Second}
	resp, err := client.Do(req)
	if err != nil {
		return nil, fmt.Errorf("failed to make request to ElevenLabs: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		return nil, fmt.Errorf("ElevenLabs API returned status %d: %s", resp.StatusCode, string(body))
	}

	// Read response body
	audioData, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, fmt.Errorf("failed to read response body: %w", err)
	}

	return audioData, nil
}