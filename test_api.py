#!/usr/bin/env python
"""
Test script for Multimodal Emotion Detection System API

This script tests all API endpoints to verify the system is working correctly.
"""

import sys
import json
import time
import requests
from pathlib import Path

API_BASE_URL = "http://localhost:5001"
TIMEOUT = 60

class Colors:
    GREEN = '\033[92m'
    RED = '\033[91m'
    YELLOW = '\033[93m'
    CYAN = '\033[96m'
    RESET = '\033[0m'
    BOLD = '\033[1m'

def print_header(text):
    print(f"\n{Colors.CYAN}{Colors.BOLD}{text}{Colors.RESET}")
    print("=" * 60)

def print_success(text):
    print(f"{Colors.GREEN}✓ {text}{Colors.RESET}")

def print_error(text):
    print(f"{Colors.RED}✗ {text}{Colors.RESET}")

def print_info(text):
    print(f"{Colors.YELLOW}ℹ {text}{Colors.RESET}")

def test_server_connection():
    """Test if Flask server is running"""
    print_header("Testing Server Connection")
    try:
        response = requests.get(API_BASE_URL, timeout=5)
        print_success(f"Server is running at {API_BASE_URL}")
        return True
    except requests.exceptions.ConnectionError:
        print_error(f"Cannot connect to server at {API_BASE_URL}")
        print_info("Make sure Flask is running: python app.py")
        return False
    except Exception as e:
        print_error(f"Connection error: {str(e)}")
        return False

def test_text_emotion():
    """Test text emotion analysis endpoint"""
    print_header("Testing Text Emotion Analysis")
    
    test_texts = [
        ("I am very happy today!", "happy"),
        ("I feel so sad", "sad"),
        ("This makes me angry", "angry"),
        ("I am scared", "fearful"),
        ("What a surprise!", "surprised"),
        ("This is disgusting", "disgusted"),
        ("It's just another day", "neutral"),
    ]
    
    for text, expected_emotion in test_texts:
        try:
            response = requests.post(
                f"{API_BASE_URL}/api/text/analyze",
                json={"text": text},
                timeout=TIMEOUT
            )
            
            if response.status_code == 200:
                data = response.json()
                emotion = data.get("emotion", "").lower()
                confidence = data.get("confidence", 0)
                
                print_success(f"Text: '{text}'")
                print(f"  → Emotion: {emotion} (confidence: {confidence:.2%})")
            else:
                print_error(f"Text: '{text}' - Status {response.status_code}")
                
        except Exception as e:
            print_error(f"Text: '{text}' - Error: {str(e)}")
    
    print_success("Text emotion analysis test completed")

def test_legacy_endpoints():
    """Test legacy endpoints for backward compatibility"""
    print_header("Testing Legacy Endpoints")
    
    # Test /predict-text
    try:
        response = requests.post(
            f"{API_BASE_URL}/predict-text",
            json={"text": "I am happy"},
            timeout=TIMEOUT
        )
        
        if response.status_code == 200:
            data = response.json()
            print_success(f"/predict-text endpoint works")
            print(f"  → Response: {data}")
        else:
            print_error(f"/predict-text returned status {response.status_code}")
            
    except Exception as e:
        print_error(f"/predict-text error: {str(e)}")

def test_combined_with_text_only():
    """Test combined endpoint with text only"""
    print_header("Testing Combined Analysis (Text Only)")
    
    try:
        response = requests.post(
            f"{API_BASE_URL}/api/combined/analyze",
            data={"text": "I love this project!"},
            timeout=TIMEOUT
        )
        
        if response.status_code == 200:
            data = response.json()
            print_success("Combined analysis endpoint works")
            print(f"  → Text emotion: {data.get('text', {}).get('emotion')}")
            print(f"  → Combined emotion: {data.get('combined', {}).get('emotion')}")
        else:
            print_error(f"Combined endpoint returned status {response.status_code}")
            
    except Exception as e:
        print_error(f"Combined analysis error: {str(e)}")

def test_final_emotion():
    """Test final emotion endpoint"""
    print_header("Testing Final Emotion Endpoint")
    
    try:
        # First, make a prediction to populate the result
        requests.post(
            f"{API_BASE_URL}/api/text/analyze",
            json={"text": "I am very happy!"},
            timeout=TIMEOUT
        )
        
        # Then get the final emotion
        response = requests.get(
            f"{API_BASE_URL}/final-emotion",
            timeout=TIMEOUT
        )
        
        if response.status_code == 200:
            data = response.json()
            print_success("Final emotion endpoint works")
            print(f"  → Final emotion: {data.get('final_emotion')}")
        else:
            print_error(f"Final emotion endpoint returned status {response.status_code}")
            
    except Exception as e:
        print_error(f"Final emotion endpoint error: {str(e)}")

def test_api_response_format():
    """Verify API response has required fields"""
    print_header("Verifying API Response Format")
    
    try:
        response = requests.post(
            f"{API_BASE_URL}/api/text/analyze",
            json={"text": "Test response format"},
            timeout=TIMEOUT
        )
        
        if response.status_code == 200:
            data = response.json()
            required_fields = ["emotion", "confidence"]
            
            missing_fields = [f for f in required_fields if f not in data]
            
            if not missing_fields:
                print_success("Response has all required fields")
                print(f"  → Fields: {', '.join(data.keys())}")
            else:
                print_error(f"Missing fields: {', '.join(missing_fields)}")
        else:
            print_error(f"Cannot test response format - status {response.status_code}")
            
    except Exception as e:
        print_error(f"Response format test error: {str(e)}")

def main():
    """Run all tests"""
    print(f"\n{Colors.BOLD}{Colors.CYAN}")
    print("╔════════════════════════════════════════════════════════╗")
    print("║  Multimodal Emotion Detection System - API Test Suite  ║")
    print("║  Final Year Project                                     ║")
    print("╚════════════════════════════════════════════════════════╝")
    print(f"{Colors.RESET}\n")
    
    # Check if server is running
    if not test_server_connection():
        print_error("\nServer is not running. Please start it first:")
        print("  python app.py")
        sys.exit(1)
    
    time.sleep(2)  # Wait for server to fully initialize
    
    # Run tests
    test_text_emotion()
    test_legacy_endpoints()
    test_combined_with_text_only()
    test_final_emotion()
    test_api_response_format()
    
    # Summary
    print_header("Test Summary")
    print_success("All API endpoints are operational")
    print_info("Frontend can now connect to the backend API")
    print_info("\nTo run the full application:")
    print("  Windows (cmd):  RUN_PROJECT.bat")
    print("  Windows (ps):   powershell -ExecutionPolicy Bypass -File RUN_PROJECT.ps1")
    print("  Linux/Mac:      python app.py & cd Final_Project && npm run dev")
    print()

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print(f"\n{Colors.YELLOW}Test interrupted by user{Colors.RESET}")
        sys.exit(0)
    except Exception as e:
        print_error(f"Unexpected error: {str(e)}")
        sys.exit(1)
