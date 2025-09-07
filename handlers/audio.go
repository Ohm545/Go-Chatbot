package handlers

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"mime/multipart"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"time"

	"github.com/cloudinary/cloudinary-go/v2"
	"github.com/cloudinary/cloudinary-go/v2/api/uploader"
	"github.com/google/generative-ai-go/genai"
	"google.golang.org/api/option"
	"gofr.dev/pkg/gofr"
)

type AudioRequest struct {
	Audio *multipart.FileHeader `file:"audio"`
}

type AudioResponse struct {
	Reply     string `json:"reply"`
	AudioPath string `json:"audioPath"`
}

type ElevenLabsRequest struct {
	Text          string                 `json:"text"`
	VoiceSettings map[string]interface{} `json:"voice_settings"`
	Language      string                 `json:"language"`
}

func AudioChatHandler(ctx *gofr.Context) (interface{}, error) {
	var req AudioRequest
	if err := ctx.Bind(&req); err != nil {
		ctx.Logger.Error("Failed to bind request", err)
		return nil, fmt.Errorf("no audio uploaded")
	}

	if req.Audio == nil {
		return nil, fmt.Errorf("no audio uploaded")
	}

	// Open the uploaded file
	file, err := req.Audio.Open()
	if err != nil {
		ctx.Logger.Error("Failed to open uploaded file", err)
		return nil, fmt.Errorf("failed to open uploaded file")
	}
	defer file.Close()

	// Create temporary file
	tempFile, err := os.CreateTemp("", "audio_*"+filepath.Ext(req.Audio.Filename))
	if err != nil {
		ctx.Logger.Error("Failed to create temp file", err)
		return nil, fmt.Errorf("failed to create temp file")
	}
	defer os.Remove(tempFile.Name())

	// Copy uploaded file to temp file
	_, err = io.Copy(tempFile, file)
	if err != nil {
		ctx.Logger.Error("Failed to copy file", err)
		return nil, fmt.Errorf("failed to copy file")
	}
	tempFile.Close()

	// 1. Upload to Cloudinary
	cld, err := cloudinary.NewFromParams(
		os.Getenv("CLOUDINARY_CLOUD_NAME"),
		os.Getenv("CLOUDINARY_API_KEY"),
		os.Getenv("CLOUDINARY_API_SECRET"),
	)
	if err != nil {
		ctx.Logger.Error("Failed to initialize Cloudinary", err)
		return nil, fmt.Errorf("failed to initialize Cloudinary")
	}

	uploadResult, err := cld.Upload.Upload(context.Background(), tempFile.Name(), uploader.UploadParams{
		ResourceType: "video",
		Folder:       "audio_files",
	})
	if err != nil {
		ctx.Logger.Error("Failed to upload to Cloudinary", err)
		return nil, fmt.Errorf("failed to upload to Cloudinary")
	}

	ctx.Logger.Info("Uploaded to Cloudinary", "url", uploadResult.SecureURL)

	// 2. Upload to Google GenAI
	genaiClient, err := genai.NewClient(context.Background(), option.WithAPIKey(os.Getenv("GOOGLE_GENAI_API_KEY")))
	if err != nil {
		ctx.Logger.Error("Failed to create GenAI client", err)
		return nil, fmt.Errorf("failed to create GenAI client")
	}
	defer genaiClient.Close()

	// Read file for GenAI upload
	fileData, err := os.ReadFile(tempFile.Name())
	if err != nil {
		ctx.Logger.Error("Failed to read temp file", err)
		return nil, fmt.Errorf("failed to read temp file")
	}

	uploadedFile, err := genaiClient.UploadFile(context.Background(), "", bytes.NewReader(fileData), &genai.UploadFileOptions{
		MIMEType: req.Audio.Header.Get("Content-Type"),
	})
	if err != nil {
		ctx.Logger.Error("Failed to upload to GenAI", err)
		return nil, fmt.Errorf("failed to upload to GenAI")
	}

	// 3. Generate content with Gemini
	model := genaiClient.GenerativeModel("gemini-1.5-pro")
	prompt := `
	You are an assistant AI. 
	1. Transcribe the user's audio accurately.
	2. Determine the language spoken.
	3. Answer the user's query clearly in the same language.
	4. At the end, output the language code (like 'en', 'hi', 'gu') in square brackets, e.g., [en].
	`

	resp, err := model.GenerateContent(context.Background(),
		genai.FileData{URI: uploadedFile.URI, MIMEType: uploadedFile.MIMEType},
		genai.Text(prompt),
	)
	if err != nil {
		ctx.Logger.Error("Failed to generate content", err)
		return nil, fmt.Errorf("failed to generate content")
	}

	var replyText string
	if len(resp.Candidates) > 0 && len(resp.Candidates[0].Content.Parts) > 0 {
		if textPart, ok := resp.Candidates[0].Content.Parts[0].(genai.Text); ok {
			replyText = string(textPart)
		}
	}

	if replyText == "" {
		replyText = "No response from Gemini."
	}

	// Extract language code
	langCodeRegex := regexp.MustCompile(`\[([a-z]{2})\]$`)
	matches := langCodeRegex.FindStringSubmatch(replyText)
	langCode := "en" // default
	if len(matches) > 1 {
		langCode = matches[1]
	}
	replyText = langCodeRegex.ReplaceAllString(replyText, "")
	replyText = strings.TrimSpace(replyText)

	// 4. Generate speech with ElevenLabs
	speechBuffer, err := generateSpeechWithElevenLabs(replyText, langCode)
	if err != nil {
		ctx.Logger.Error("Failed to generate speech", err)
		return nil, fmt.Errorf("failed to generate speech")
	}

	// Save audio file
	audioDir := "public/audio"
	if err := os.MkdirAll(audioDir, 0755); err != nil {
		ctx.Logger.Error("Failed to create audio directory", err)
		return nil, fmt.Errorf("failed to create audio directory")
	}

	audioFileName := fmt.Sprintf("reply_%d.mp3", time.Now().UnixNano())
	audioPath := filepath.Join(audioDir, audioFileName)

	if err := os.WriteFile(audioPath, speechBuffer, 0644); err != nil {
		ctx.Logger.Error("Failed to save audio file", err)
		return nil, fmt.Errorf("failed to save audio file")
	}

	return AudioResponse{
		Reply:     replyText,
		AudioPath: "/audio/" + audioFileName,
	}, nil
}

func generateSpeechWithElevenLabs(text, langCode string) ([]byte, error) {
	apiKey := os.Getenv("ELEVEN_LABS_API_KEY")
	voiceID := os.Getenv("ELEVEN_VOICE_ID")

	if apiKey == "" {
		apiKey = "sk_f916a049bd3c49708251e06775c87c0e898edb1ec9732a71" // fallback
	}
	if voiceID == "" {
		voiceID = "iWNf11sz1GrUE4ppxTOL" // fallback
	}

	reqBody := ElevenLabsRequest{
		Text: text,
		VoiceSettings: map[string]interface{}{
			"stability":        0.5,
			"similarity_boost": 0.75,
		},
		Language: langCode,
	}

	jsonData, err := json.Marshal(reqBody)
	if err != nil {
		return nil, fmt.Errorf("failed to marshal request: %w", err)
	}

	url := fmt.Sprintf("https://api.elevenlabs.io/v1/text-to-speech/%s", voiceID)
	req, err := http.NewRequest("POST", url, bytes.NewBuffer(jsonData))
	if err != nil {
		return nil, fmt.Errorf("failed to create request: %w", err)
	}

	req.Header.Set("xi-api-key", apiKey)
	req.Header.Set("Content-Type", "application/json")

	client := &http.Client{Timeout: 30 * time.Second}
	resp, err := client.Do(req)
	if err != nil {
		return nil, fmt.Errorf("failed to make request: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("ElevenLabs API error: %s", resp.Status)
	}

	buffer, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, fmt.Errorf("failed to read response: %w", err)
	}

	return buffer, nil
}
