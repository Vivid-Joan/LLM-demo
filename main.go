package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"sync"
	"time"
)

// define model config
type ModelConfig struct {
	Name    string
	BaseURL string
	Key     string
	Model   string
}

// define request struct
type ChatRequest struct {
	Model    string    `json:"model"`
	Messages []Message `json:"messages"`
	Stream   bool      `json:"stream"`
}

type Message struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

// define response struct
type ChatResponse struct {
	ModelName string
	Content   string
	Error     error
}

type ChatCompletionResponse struct {
	Choices []struct {
		Message struct {
			Content string `json:"content"`
			Role    string `json:"role"`
		} `json:"message"`
	} `json:"choices"`
}

var historyMap = make(map[string][]Message)
var printMutex sync.Mutex

func main() {
	// init model config
	models := []ModelConfig{
		{
			Name:    "DeepSeek-V3",
			BaseURL: "https://api.deepseek.com/chat/completions",
			Key:     os.Getenv("DEEPSEEK_API_KEY"),
			Model:   "deepseek-chat",
		},
	}
	// get user input
	fmt.Println("🤖 智能多模型助手 (带记忆版) 已启动")
	fmt.Println("💡 提示：输入 'clear' 清空记忆，输入 'q' 退出")
	fmt.Println("-------------------------------")
	reader := bufio.NewReader(os.Stdin)
	for {
		fmt.Print("\n👤 你: ")
		question, err := reader.ReadString('\n')
		if err != nil {
			fmt.Printf("读取输入失败: %v\n", err)
			continue
		}
		question = strings.TrimSpace(question)
		if question == "q" {
			fmt.Println("👋 再见！")
			break
		}

		if question == "clear" {
			historyMap = make(map[string][]Message)
			fmt.Println("🧹 记忆已清空！")
			continue
		}

		if question == "" {
			continue
		}

		fmt.Printf("\n⏳正在向 %d 个模型提问……\n", len(models))

		// call model API
		var wg sync.WaitGroup
		resultChan := make(chan string, len(models))
		startTime := time.Now()
		fmt.Println("-------------------------------")
		for _, cfg := range models {
			wg.Add(1)
			go func(m ModelConfig) {
				defer wg.Done()
				resp := callLLMStream(m, question)
				resultChan <- resp
			}(cfg)
		}

		go func() {
			wg.Wait()
			close(resultChan)
		}()

		// collect results
		var finalResults []string
		for res := range resultChan {
			finalResults = append(finalResults, res)
		}

		for i, text := range finalResults {
			modelName := models[i].Name
			historyMap[modelName] = append(historyMap[modelName], Message{
				Role:    "assistant",
				Content: text,
			})
		}
		fmt.Println("-------------------------------")
		fmt.Printf("所有模型响应已收集 (总耗时 %.2fs)\n", time.Since(startTime).Seconds())
	}
}

func callLLM(cfg ModelConfig, prompt string) ChatResponse {
	// create request body
	reqBody := ChatRequest{
		Model: cfg.Model,
		Messages: []Message{
			{
				Role:    "user",
				Content: prompt,
			},
		},
	}

	jsonData, err := json.Marshal(reqBody)
	if err != nil {
		return ChatResponse{
			ModelName: cfg.Name,
			Error:     fmt.Errorf("failed to marshal request: %v", err),
		}
	}

	// create HTTP request
	req, err := http.NewRequest("POST", cfg.BaseURL, bytes.NewBuffer(jsonData))
	if err != nil {
		return ChatResponse{
			ModelName: cfg.Name,
			Error:     fmt.Errorf("failed to create request: %v", err),
		}
	}

	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer "+cfg.Key)

	// send request
	client := &http.Client{}
	resp, err := client.Do(req)
	if err != nil {
		return ChatResponse{
			ModelName: cfg.Name,
			Error:     fmt.Errorf("failed to send request: %v", err),
		}
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		return ChatResponse{
			ModelName: cfg.Name,
			Error:     fmt.Errorf("non-200 response: %d", resp.StatusCode),
		}
	}

	// parse response
	body, _ := io.ReadAll(resp.Body)
	var result ChatCompletionResponse
	if err := json.Unmarshal(body, &result); err != nil {
		return ChatResponse{
			ModelName: cfg.Name,
			Error:     fmt.Errorf("failed to parse response: %v", err),
		}
	}

	// extract answer from response
	answer := result.Choices[0].Message.Content
	return ChatResponse{
		ModelName: cfg.Name,
		Content:   answer,
	}

}
func callLLMWithHistory(cfg ModelConfig, prompt string) ChatResponse {
	// Get the conversation history for this model
	var messages []Message
	if history, exists := historyMap[cfg.Name]; exists {
		messages = append(messages, history...)
	}

	// create request body
	messages = append(messages, Message{
		Role:    "user",
		Content: prompt,
	})
	reqBody := ChatRequest{
		Model:    cfg.Model,
		Messages: messages,
	}

	jsonData, err := json.Marshal(reqBody)
	if err != nil {
		return ChatResponse{
			ModelName: cfg.Name,
			Error:     fmt.Errorf("failed to marshal request: %v", err),
		}
	}

	// create HTTP request
	req, err := http.NewRequest("POST", cfg.BaseURL, bytes.NewBuffer(jsonData))
	if err != nil {
		return ChatResponse{
			ModelName: cfg.Name,
			Error:     fmt.Errorf("failed to create request: %v", err),
		}
	}

	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer "+cfg.Key)

	// send request
	client := &http.Client{Timeout: 60 * time.Second}
	resp, err := client.Do(req)
	if err != nil {
		return ChatResponse{
			ModelName: cfg.Name,
			Error:     fmt.Errorf("failed to send request: %v", err),
		}
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		return ChatResponse{
			ModelName: cfg.Name,
			Error:     fmt.Errorf("non-200 response: %d", resp.StatusCode),
		}
	}

	// parse response
	body, _ := io.ReadAll(resp.Body)
	var result ChatCompletionResponse
	if err := json.Unmarshal(body, &result); err != nil {
		return ChatResponse{
			ModelName: cfg.Name,
			Error:     fmt.Errorf("failed to parse response: %v", err),
		}
	}

	// extract answer from response
	answer := result.Choices[0].Message.Content
	return ChatResponse{
		ModelName: cfg.Name,
		Content:   answer,
	}
}

func callLLMStream(cfg ModelConfig, prompt string) string {
	// Get the conversation history for this model
	var messages []Message
	if history, exists := historyMap[cfg.Name]; exists {
		messages = append(messages, history...)
	}

	// create request body
	messages = append(messages, Message{
		Role:    "user",
		Content: prompt,
	})
	reqBody := ChatRequest{
		Model:    cfg.Model,
		Messages: messages,
		Stream:   true,
	}

	jsonData, err := json.Marshal(reqBody)
	if err != nil {
		return fmt.Sprintf("❌[%s]failed to marshal request: %v", cfg.Name, err)
	}

	// create HTTP request
	req, err := http.NewRequest("POST", cfg.BaseURL, bytes.NewBuffer(jsonData))
	if err != nil {
		return fmt.Sprintf("❌[%s]failed to create request: %v", cfg.Name, err)
	}

	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer "+cfg.Key)

	// send request
	client := &http.Client{Timeout: 120 * time.Second}
	resp, err := client.Do(req)
	if err != nil {
		return fmt.Sprintf("❌[%s]failed to send request: %v", cfg.Name, err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		return fmt.Sprintf("❌[%s]non-200 response: [%d] %s", cfg.Name, resp.StatusCode, string(body))
	}

	//stream read
	printMutex.Lock()
	fmt.Printf("🤖 [%s]: ", cfg.Name)
	printMutex.Unlock()

	// parse response
	var fullContent strings.Builder
	reader := bufio.NewReader(resp.Body)
	for {
		line, err := reader.ReadBytes('\n')
		if err != nil {
			if err == io.EOF {
				break
			}
			return fmt.Sprintf("❌[%s]failed to read stream : %v", cfg.Name, err)
		}

		lineStr := strings.TrimSpace(string(line))
		// skip empty line
		if lineStr == "" {
			continue
		}

		// parse SSE data
		jsonStr := lineStr
		if strings.HasPrefix(lineStr, "data: ") {
			jsonStr = strings.TrimPrefix(lineStr, "data: ")
		}

		// handle end of stream
		if jsonStr == "[DONE]" {
			break
		}

		// parse json
		var chunk map[string]interface{}
		if err := json.Unmarshal([]byte(jsonStr), &chunk); err != nil {
			continue
		}

		if choices, ok := chunk["choices"].([]interface{}); ok && len(choices) > 0 {
			if choice, ok := choices[0].(map[string]interface{}); ok {
				if delta, ok := choice["delta"].(map[string]interface{}); ok {
					if content, ok := delta["content"].(string); ok {
						printMutex.Lock()
						fmt.Print(content)
						// force flash
						os.Stdout.Write([]byte{})
						printMutex.Unlock()

						fullContent.WriteString(content)
					}
				}
			}
		}
	}

	printMutex.Lock()
	fmt.Println()
	printMutex.Unlock()

	return fullContent.String()
}
