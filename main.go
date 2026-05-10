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
	Model   string    `json:"model"`
	Message []Message `json:"messages"`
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
		fmt.Print("\n请输入问题: ")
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
		resultChan := make(chan ChatResponse, len(models))
		startTime := time.Now()

		for _, cfg := range models {
			wg.Add(1)
			go func(m ModelConfig) {
				defer wg.Done()
				resp := callLLMWithHistory(m, question)
				resultChan <- resp
			}(cfg)
		}

		go func() {
			wg.Wait()
			close(resultChan)
		}()

		fmt.Println("-------------------------------")
		// collect results
		count := 0
		for res := range resultChan {
			count++
			if res.Error != nil {
				fmt.Printf("❌模型 [%s] 调用失败: %v\n", res.ModelName, res.Error)
			} else {
				fmt.Printf("✅模型 [%s] (耗时 %.2fs):\n%s\n", res.ModelName, time.Since(startTime).Seconds(), res.Content)
				// update history
				historyMap[res.ModelName] = append(historyMap[res.ModelName], Message{
					Role:    "assistant",
					Content: res.Content,
				})
			}

			if count < len(models) {
				fmt.Println("----")
			}
		}
		fmt.Println("-------------------------------")
		fmt.Printf("所有模型响应已收集 (总耗时 %.2fs)\n", time.Since(startTime).Seconds())
	}
}

func callLLM(cfg ModelConfig, prompt string) ChatResponse {
	// create request body
	reqBody := ChatRequest{
		Model: cfg.Model,
		Message: []Message{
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
		Model:   cfg.Model,
		Message: messages,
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
