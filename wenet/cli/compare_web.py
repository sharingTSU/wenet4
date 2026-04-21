# Copyright (c) 2026 Wenet Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import tempfile
from typing import List, Dict, Optional

import torch
from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename

from wenet.cli.model import load_model
from wenet.cli.compare_models import (
    process_recognition_result,
    align_results_by_time,
    get_audio_files,
)

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024
app.config['UPLOAD_FOLDER'] = tempfile.mkdtemp()

ALLOWED_EXTENSIONS = {'wav', 'flac', 'mp3', 'ogg', 'm4a'}

models: Dict[str, object] = {}


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route('/')
def index():
    return render_template('compare_index.html')


@app.route('/api/models', methods=['GET'])
def get_available_models():
    available_models = [
        'wenetspeech',
        'paraformer',
        'firered',
        'sensevoice_small',
        'whisper-tiny',
        'whisper-base',
        'whisper-small',
        'whisper-medium',
        'whisper-large-v3',
        'whisper-large-v3-turbo',
    ]
    return jsonify({'models': available_models})


@app.route('/api/load_model', methods=['POST'])
def load_model_api():
    data = request.json
    model_name = data.get('model_name')
    model_id = data.get('model_id')
    device = data.get('device', 'cpu')

    if not model_name or not model_id:
        return jsonify({'error': 'Model name and ID are required'}), 400

    try:
        model = load_model(model_name, device=device)
        model.eval()
        models[model_id] = model
        return jsonify({'success': True, 'message': f'Model {model_name} loaded successfully'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/recognize', methods=['POST'])
def recognize():
    if 'audio' not in request.files:
        return jsonify({'error': 'No audio file provided'}), 400

    audio_file = request.files['audio']
    if audio_file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    model1_id = request.form.get('model1')
    model2_id = request.form.get('model2')

    if not model1_id or not model2_id:
        return jsonify({'error': 'Both models must be selected'}), 400

    if model1_id not in models or model2_id not in models:
        return jsonify({'error': 'Models not loaded'}), 400

    if audio_file and allowed_file(audio_file.filename):
        filename = secure_filename(audio_file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        audio_file.save(filepath)

        try:
            model1 = models[model1_id]
            model2 = models[model2_id]

            with torch.no_grad():
                result1 = model1.transcribe(filepath)
                result2 = model2.transcribe(filepath)

            processed1 = process_recognition_result(result1, model1)
            processed2 = process_recognition_result(result2, model2)

            aligned_segments = align_results_by_time(processed1, processed2)

            comparison_result = {
                'audio_file': filename,
                'text1': processed1['text'],
                'text2': processed2['text'],
                'segments': aligned_segments,
            }

            os.remove(filepath)
            return jsonify(comparison_result)

        except Exception as e:
            if os.path.exists(filepath):
                os.remove(filepath)
            return jsonify({'error': str(e)}), 500

    return jsonify({'error': 'Invalid file type'}), 400


@app.route('/api/recognize_directory', methods=['POST'])
def recognize_directory():
    data = request.json
    audio_dir = data.get('audio_dir')
    model1_id = data.get('model1')
    model2_id = data.get('model2')

    if not audio_dir or not os.path.isdir(audio_dir):
        return jsonify({'error': 'Invalid directory path'}), 400

    if not model1_id or not model2_id:
        return jsonify({'error': 'Both models must be selected'}), 400

    if model1_id not in models or model2_id not in models:
        return jsonify({'error': 'Models not loaded'}), 400

    try:
        audio_files = get_audio_files(audio_dir)
        if not audio_files:
            return jsonify({'error': 'No audio files found in directory'}), 400

        model1 = models[model1_id]
        model2 = models[model2_id]

        results = []
        with torch.no_grad():
            for audio_file in audio_files:
                result1 = model1.transcribe(audio_file)
                result2 = model2.transcribe(audio_file)

                processed1 = process_recognition_result(result1, model1)
                processed2 = process_recognition_result(result2, model2)

                aligned_segments = align_results_by_time(processed1, processed2)

                results.append({
                    'audio_file': audio_file,
                    'text1': processed1['text'],
                    'text2': processed2['text'],
                    'segments': aligned_segments,
                })

        return jsonify({'results': results, 'total': len(results)})

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/static/<path:filename>')
def serve_static(filename):
    return send_from_directory('static', filename)


def create_templates():
    template_dir = os.path.join(os.path.dirname(__file__), 'templates')
    os.makedirs(template_dir, exist_ok=True)

    template_content = '''<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>语音识别模型对比工具</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }
        
        .container {
            max-width: 1400px;
            margin: 0 auto;
        }
        
        h1 {
            text-align: center;
            color: white;
            margin-bottom: 30px;
            font-size: 2.5em;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.2);
        }
        
        .card {
            background: white;
            border-radius: 15px;
            padding: 25px;
            margin-bottom: 20px;
            box-shadow: 0 10px 40px rgba(0,0,0,0.2);
        }
        
        .card h2 {
            color: #333;
            margin-bottom: 20px;
            font-size: 1.5em;
            border-bottom: 2px solid #667eea;
            padding-bottom: 10px;
        }
        
        .form-group {
            margin-bottom: 20px;
        }
        
        .form-group label {
            display: block;
            margin-bottom: 8px;
            color: #555;
            font-weight: 600;
        }
        
        .form-group select,
        .form-group input[type="text"],
        .form-group input[type="file"] {
            width: 100%;
            padding: 12px 15px;
            border: 2px solid #e1e5eb;
            border-radius: 8px;
            font-size: 14px;
            transition: border-color 0.3s;
        }
        
        .form-group select:focus,
        .form-group input[type="text"]:focus {
            outline: none;
            border-color: #667eea;
        }
        
        .model-selection {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 20px;
        }
        
        .model-box {
            background: #f8f9fa;
            padding: 20px;
            border-radius: 10px;
            border: 2px solid #e1e5eb;
        }
        
        .model-box h3 {
            color: #667eea;
            margin-bottom: 15px;
        }
        
        .btn {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 12px 30px;
            border: none;
            border-radius: 8px;
            font-size: 16px;
            font-weight: 600;
            cursor: pointer;
            transition: transform 0.2s, box-shadow 0.2s;
        }
        
        .btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 5px 20px rgba(102, 126, 234, 0.4);
        }
        
        .btn:disabled {
            background: #ccc;
            cursor: not-allowed;
            transform: none;
            box-shadow: none;
        }
        
        .btn-small {
            padding: 8px 20px;
            font-size: 14px;
        }
        
        .btn-success {
            background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        }
        
        .tabs {
            display: flex;
            gap: 10px;
            margin-bottom: 20px;
        }
        
        .tab {
            padding: 10px 20px;
            background: #f8f9fa;
            border: 2px solid #e1e5eb;
            border-radius: 8px;
            cursor: pointer;
            font-weight: 600;
            color: #555;
            transition: all 0.3s;
        }
        
        .tab.active {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border-color: transparent;
        }
        
        .tab-content {
            display: none;
        }
        
        .tab-content.active {
            display: block;
        }
        
        .results-container {
            margin-top: 20px;
        }
        
        .result-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 15px;
            padding: 15px;
            background: #f8f9fa;
            border-radius: 10px;
        }
        
        .result-header h3 {
            color: #333;
        }
        
        .comparison-table {
            width: 100%;
            border-collapse: collapse;
            margin-top: 15px;
        }
        
        .comparison-table th,
        .comparison-table td {
            padding: 12px 15px;
            text-align: left;
            border-bottom: 1px solid #e1e5eb;
        }
        
        .comparison-table th {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            font-weight: 600;
        }
        
        .comparison-table tr:hover {
            background: #f8f9fa;
        }
        
        .comparison-table td:nth-child(1) {
            font-family: 'Courier New', monospace;
            color: #667eea;
            font-weight: 600;
        }
        
        .different {
            background: #fff3cd !important;
        }
        
        .different td:nth-child(2),
        .different td:nth-child(3) {
            color: #d63384;
            font-weight: 600;
        }
        
        .loading {
            text-align: center;
            padding: 40px;
            color: #667eea;
        }
        
        .spinner {
            border: 4px solid #f3f3f3;
            border-top: 4px solid #667eea;
            border-radius: 50%;
            width: 40px;
            height: 40px;
            animation: spin 1s linear infinite;
            margin: 0 auto 15px;
        }
        
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
        
        .error {
            background: #f8d7da;
            color: #721c24;
            padding: 15px;
            border-radius: 8px;
            margin: 15px 0;
            border: 1px solid #f5c6cb;
        }
        
        .success {
            background: #d4edda;
            color: #155724;
            padding: 15px;
            border-radius: 8px;
            margin: 15px 0;
            border: 1px solid #c3e6cb;
        }
        
        .audio-player {
            margin: 15px 0;
            width: 100%;
        }
        
        .segment-group {
            margin-bottom: 20px;
            border: 1px solid #e1e5eb;
            border-radius: 10px;
            overflow: hidden;
        }
        
        .segment-header {
            background: #f8f9fa;
            padding: 10px 15px;
            font-weight: 600;
            color: #667eea;
            border-bottom: 1px solid #e1e5eb;
        }
        
        .segment-content {
            padding: 15px;
        }
        
        .row-label {
            font-weight: 600;
            color: #667eea;
            min-width: 80px;
            display: inline-block;
        }
        
        .row-content {
            margin-left: 10px;
        }
        
        .diff-indicator {
            display: inline-block;
            background: #d63384;
            color: white;
            padding: 2px 8px;
            border-radius: 4px;
            font-size: 12px;
            margin-left: 10px;
        }
        
        .device-selector {
            display: flex;
            gap: 10px;
            align-items: center;
        }
        
        .device-selector select {
            width: auto;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>🎤 语音识别模型对比工具</h1>
        
        <div class="card">
            <h2>📦 模型加载</h2>
            <div class="model-selection">
                <div class="model-box">
                    <h3>模型 1</h3>
                    <div class="form-group">
                        <label for="model1-select">选择模型</label>
                        <select id="model1-select">
                            <option value="">-- 请选择模型 --</option>
                        </select>
                    </div>
                    <div class="form-group">
                        <label>或输入本地模型路径</label>
                        <input type="text" id="model1-path" placeholder="例如: /path/to/model/dir">
                    </div>
                    <button class="btn btn-small" id="load-model1" onclick="loadModel('model1')">加载模型 1</button>
                    <span id="model1-status" style="margin-left: 10px;"></span>
                </div>
                <div class="model-box">
                    <h3>模型 2</h3>
                    <div class="form-group">
                        <label for="model2-select">选择模型</label>
                        <select id="model2-select">
                            <option value="">-- 请选择模型 --</option>
                        </select>
                    </div>
                    <div class="form-group">
                        <label>或输入本地模型路径</label>
                        <input type="text" id="model2-path" placeholder="例如: /path/to/model/dir">
                    </div>
                    <button class="btn btn-small" id="load-model2" onclick="loadModel('model2')">加载模型 2</button>
                    <span id="model2-status" style="margin-left: 10px;"></span>
                </div>
            </div>
            <div class="form-group" style="margin-top: 20px;">
                <label>计算设备</label>
                <div class="device-selector">
                    <select id="device-select">
                        <option value="cpu">CPU</option>
                        <option value="cuda">CUDA (GPU)</option>
                        <option value="npu">NPU</option>
                    </select>
                </div>
            </div>
        </div>
        
        <div class="card">
            <h2>🎵 音频输入</h2>
            <div class="tabs">
                <div class="tab active" onclick="switchTab('upload')">上传文件</div>
                <div class="tab" onclick="switchTab('directory')">目录路径</div>
            </div>
            
            <div id="upload-tab" class="tab-content active">
                <div class="form-group">
                    <label for="audio-file">选择音频文件</label>
                    <input type="file" id="audio-file" accept=".wav,.flac,.mp3,.ogg,.m4a">
                </div>
                <button class="btn" onclick="recognizeFile()">开始对比识别</button>
            </div>
            
            <div id="directory-tab" class="tab-content">
                <div class="form-group">
                    <label for="audio-dir">音频目录路径</label>
                    <input type="text" id="audio-dir" placeholder="例如: /path/to/audio/directory">
                </div>
                <button class="btn" onclick="recognizeDirectory()">批量对比识别</button>
            </div>
        </div>
        
        <div class="card">
            <h2>📊 识别结果对比</h2>
            <div id="results-container" class="results-container">
                <p style="color: #888; text-align: center; padding: 40px;">请加载模型并选择音频文件开始对比</p>
            </div>
        </div>
    </div>
    
    <script>
        let modelsLoaded = { model1: false, model2: false };
        
        async function loadAvailableModels() {
            try {
                const response = await fetch('/api/models');
                const data = await response.json();
                
                const model1Select = document.getElementById('model1-select');
                const model2Select = document.getElementById('model2-select');
                
                data.models.forEach(model => {
                    const option1 = document.createElement('option');
                    option1.value = model;
                    option1.textContent = model;
                    model1Select.appendChild(option1);
                    
                    const option2 = document.createElement('option');
                    option2.value = model;
                    option2.textContent = model;
                    model2Select.appendChild(option2);
                });
            } catch (error) {
                console.error('Failed to load models:', error);
            }
        }
        
        async function loadModel(modelId) {
            const select = document.getElementById(modelId + '-select');
            const pathInput = document.getElementById(modelId + '-path');
            const statusSpan = document.getElementById(modelId + '-status');
            const loadBtn = document.getElementById('load-' + modelId);
            
            const modelName = pathInput.value || select.value;
            
            if (!modelName) {
                statusSpan.innerHTML = '<span style="color: #d63384;">请选择或输入模型</span>';
                return;
            }
            
            statusSpan.innerHTML = '<span style="color: #667eea;">加载中...</span>';
            loadBtn.disabled = true;
            
            const device = document.getElementById('device-select').value;
            
            try {
                const response = await fetch('/api/load_model', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        model_name: modelName,
                        model_id: modelId,
                        device: device
                    })
                });
                
                const data = await response.json();
                
                if (response.ok) {
                    statusSpan.innerHTML = '<span style="color: #155724;">✓ 已加载</span>';
                    modelsLoaded[modelId] = true;
                } else {
                    statusSpan.innerHTML = '<span style="color: #d63384;">加载失败: ' + data.error + '</span>';
                }
            } catch (error) {
                statusSpan.innerHTML = '<span style="color: #d63384;">加载失败: ' + error.message + '</span>';
            }
            
            loadBtn.disabled = false;
        }
        
        function switchTab(tab) {
            document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
            document.querySelectorAll('.tab-content').forEach(t => t.classList.remove('active'));
            
            event.target.classList.add('active');
            document.getElementById(tab + '-tab').classList.add('active');
        }
        
        async function recognizeFile() {
            if (!modelsLoaded.model1 || !modelsLoaded.model2) {
                showError('请先加载两个模型');
                return;
            }
            
            const fileInput = document.getElementById('audio-file');
            if (!fileInput.files || fileInput.files.length === 0) {
                showError('请选择音频文件');
                return;
            }
            
            showLoading();
            
            const formData = new FormData();
            formData.append('audio', fileInput.files[0]);
            formData.append('model1', 'model1');
            formData.append('model2', 'model2');
            
            try {
                const response = await fetch('/api/recognize', {
                    method: 'POST',
                    body: formData
                });
                
                const data = await response.json();
                
                if (response.ok) {
                    displayResults([data]);
                } else {
                    showError(data.error || '识别失败');
                }
            } catch (error) {
                showError('请求失败: ' + error.message);
            }
        }
        
        async function recognizeDirectory() {
            if (!modelsLoaded.model1 || !modelsLoaded.model2) {
                showError('请先加载两个模型');
                return;
            }
            
            const dirInput = document.getElementById('audio-dir');
            if (!dirInput.value) {
                showError('请输入音频目录路径');
                return;
            }
            
            showLoading();
            
            try {
                const response = await fetch('/api/recognize_directory', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        audio_dir: dirInput.value,
                        model1: 'model1',
                        model2: 'model2'
                    })
                });
                
                const data = await response.json();
                
                if (response.ok) {
                    displayResults(data.results);
                } else {
                    showError(data.error || '识别失败');
                }
            } catch (error) {
                showError('请求失败: ' + error.message);
            }
        }
        
        function showLoading() {
            const container = document.getElementById('results-container');
            container.innerHTML = `
                <div class="loading">
                    <div class="spinner"></div>
                    <p>正在进行语音识别对比，请稍候...</p>
                </div>
            `;
        }
        
        function showError(message) {
            const container = document.getElementById('results-container');
            container.innerHTML = `<div class="error">❌ ${message}</div>`;
        }
        
        function displayResults(results) {
            const container = document.getElementById('results-container');
            let html = '';
            
            results.forEach((result, idx) => {
                html += `
                    <div style="margin-bottom: 30px;">
                        <div class="result-header">
                            <h3>📁 ${result.audio_file}</h3>
                        </div>
                        
                        <div style="margin-bottom: 20px; padding: 15px; background: #f8f9fa; border-radius: 10px;">
                            <h4 style="margin-bottom: 10px; color: #333;">整体识别结果对比</h4>
                            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 15px;">
                                <div style="padding: 15px; background: white; border-radius: 8px; border-left: 4px solid #667eea;">
                                    <div style="font-weight: 600; color: #667eea; margin-bottom: 8px;">模型 1</div>
                                    <div>${result.text1}</div>
                                </div>
                                <div style="padding: 15px; background: white; border-radius: 8px; border-left: 4px solid #764ba2;">
                                    <div style="font-weight: 600; color: #764ba2; margin-bottom: 8px;">模型 2</div>
                                    <div>${result.text2}</div>
                                </div>
                            </div>
                        </div>
                        
                        <h4 style="margin-bottom: 15px; color: #333;">📊 按时间戳对齐对比</h4>
                `;
                
                if (result.segments && result.segments.length > 0) {
                    html += `
                        <table class="comparison-table">
                            <thead>
                                <tr>
                                    <th>时间戳</th>
                                    <th>模型 1</th>
                                    <th>模型 2</th>
                                </tr>
                            </thead>
                            <tbody>
                    `;
                    
                    result.segments.forEach(segment => {
                        const isDifferent = segment.text1 !== segment.text2;
                        const rowClass = isDifferent ? 'different' : '';
                        const diffIndicator = isDifferent ? '<span class="diff-indicator">差异</span>' : '';
                        
                        html += `
                            <tr class="${rowClass}">
                                <td>[${segment.start.toFixed(2)}s - ${segment.end.toFixed(2)}s]</td>
                                <td>${segment.text1 || '(无)'}</td>
                                <td>${segment.text2 || '(无)'} ${diffIndicator}</td>
                            </tr>
                        `;
                    });
                    
                    html += `
                            </tbody>
                        </table>
                    `;
                }
                
                html += `</div>`;
            });
            
            container.innerHTML = html;
        }
        
        loadAvailableModels();
    </script>
</body>
</html>
'''

    template_path = os.path.join(template_dir, 'compare_index.html')
    with open(template_path, 'w', encoding='utf-8') as f:
        f.write(template_content)


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Web interface for comparing ASR models')
    parser.add_argument('--host', type=str, default='0.0.0.0', help='Host to run the server')
    parser.add_argument('--port', type=int, default=5000, help='Port to run the server')
    parser.add_argument('--debug', action='store_true', help='Enable debug mode')
    
    args = parser.parse_args()
    
    create_templates()
    
    print(f"Starting Web interface at http://{args.host}:{args.port}")
    print("Press Ctrl+C to stop the server")
    
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == '__main__':
    main()
