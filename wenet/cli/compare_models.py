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

import argparse
import os
import sys
from typing import List, Tuple, Optional

import torch

from wenet.cli.model import load_model
from wenet.utils.ctc_utils import gen_timestamps_from_peak


def get_args():
    parser = argparse.ArgumentParser(
        description='Compare recognition results between two ASR models')
    parser.add_argument('audio_path',
                        help='Audio file or directory containing audio files to recognize')
    parser.add_argument('-m1',
                        '--model1',
                        required=True,
                        help='First model name or local model dir')
    parser.add_argument('-m2',
                        '--model2',
                        required=True,
                        help='Second model name or local model dir')
    parser.add_argument('--device',
                        type=str,
                        default='cpu',
                        choices=["cpu", "npu", "cuda"],
                        help='Accelerator to use')
    parser.add_argument('--show_tokens_info',
                        action='store_true',
                        help='Whether to output token level information')
    parser.add_argument('--output_file',
                        type=str,
                        default=None,
                        help='Output file to save comparison results')
    parser.add_argument('--format',
                        type=str,
                        default='table',
                        choices=['table', 'json', 'csv'],
                        help='Output format')
    args = parser.parse_args()
    return args


def is_audio_file(file_path: str) -> bool:
    """Check if a file is an audio file."""
    audio_extensions = {'.wav', '.flac', '.mp3', '.ogg', '.m4a'}
    return os.path.splitext(file_path)[1].lower() in audio_extensions


def get_audio_files(audio_path: str) -> List[str]:
    """Get all audio files from a file or directory."""
    if os.path.isfile(audio_path):
        if is_audio_file(audio_path):
            return [os.path.abspath(audio_path)]
        else:
            return []
    
    audio_files = []
    for root, _, files in os.walk(audio_path):
        for file in files:
            if is_audio_file(file):
                audio_files.append(os.path.join(root, file))
    return sorted(audio_files)


def frame_to_time(frame: int, subsampling_rate: int = 4,
                  frame_shift_ms: int = 10) -> float:
    """Convert frame index to time in seconds."""
    return frame * subsampling_rate * frame_shift_ms / 1000.0


def align_results_by_time(results1: dict, results2: dict,
                           tolerance: float = 0.5) -> List[dict]:
    """
    Align recognition results from two models based on timestamps.
    
    Args:
        results1: Recognition results from model 1
        results2: Recognition results from model 2
        tolerance: Time tolerance in seconds for alignment
    
    Returns:
        List of aligned segments with timestamps and texts from both models
    """
    segments1 = results1.get('segments', [])
    segments2 = results2.get('segments', [])
    
    if not segments1 and not segments2:
        return []
    
    all_segments = []
    
    for seg1 in segments1:
        start1, end1 = seg1['start'], seg1['end']
        best_match = None
        best_overlap = 0
        
        for seg2 in segments2:
            start2, end2 = seg2['start'], seg2['end']
            
            overlap_start = max(start1, start2)
            overlap_end = min(end1, end2)
            overlap = max(0, overlap_end - overlap_start)
            
            if overlap > best_overlap:
                best_overlap = overlap
                best_match = seg2
        
        if best_match and best_overlap > 0:
            aligned_seg = {
                'start': min(start1, best_match['start']),
                'end': max(end1, best_match['end']),
                'text1': seg1['text'],
                'text2': best_match['text'],
                'tokens1': seg1.get('tokens', []),
                'tokens2': best_match.get('tokens', []),
                'times1': seg1.get('times', []),
                'times2': best_match.get('times', []),
            }
            all_segments.append(aligned_seg)
        else:
            all_segments.append({
                'start': start1,
                'end': end1,
                'text1': seg1['text'],
                'text2': '',
                'tokens1': seg1.get('tokens', []),
                'tokens2': [],
                'times1': seg1.get('times', []),
                'times2': [],
            })
    
    for seg2 in segments2:
        found = False
        for seg in all_segments:
            if seg['text2'] == seg2['text'] and abs(seg['start'] - seg2['start']) < tolerance:
                found = True
                break
        if not found:
            all_segments.append({
                'start': seg2['start'],
                'end': seg2['end'],
                'text1': '',
                'text2': seg2['text'],
                'tokens1': [],
                'tokens2': seg2.get('tokens', []),
                'times1': [],
                'times2': seg2.get('times', []),
            })
    
    all_segments.sort(key=lambda x: x['start'])
    return all_segments


def process_recognition_result(result, model) -> dict:
    """
    Process recognition result to extract segments with timestamps.
    
    Args:
        result: DecodeResult from model.transcribe()
        model: The ASR model
    
    Returns:
        Dictionary containing text and segments with timestamps
    """
    output = {
        'text': result.text,
        'segments': []
    }
    
    if hasattr(result, 'times') and result.times is not None:
        subsampling_rate = model.subsampling_rate() if hasattr(model, 'subsampling_rate') else 4
        
        tokens = result.tokens
        times = result.times
        
        if len(tokens) == len(times):
            text_tokens = model.tokenizer.detokenize(tokens)
            
            peak_times = [frame_to_time(t, subsampling_rate) for t in times]
            
            if len(peak_times) > 0:
                max_duration = peak_times[-1] + 0.5
                time_intervals = gen_timestamps_from_peak(
                    [t for t in times],
                    max_duration=max_duration,
                    frame_rate=subsampling_rate * 0.01
                )
                
                for i, (token, (start, end)) in enumerate(zip(text_tokens, time_intervals)):
                    segment = {
                        'start': start,
                        'end': end,
                        'text': token,
                        'tokens': [tokens[i]],
                        'times': [times[i]],
                    }
                    output['segments'].append(segment)
    
    if not output['segments']:
        output['segments'] = [{
            'start': 0.0,
            'end': 0.0,
            'text': result.text,
            'tokens': result.tokens,
            'times': result.times if hasattr(result, 'times') else None,
        }]
    
    return output


def format_output_table(audio_file: str, aligned_segments: List[dict],
                        show_tokens_info: bool = False) -> str:
    """Format comparison results as table."""
    lines = []
    lines.append("=" * 80)
    lines.append(f"Audio File: {audio_file}")
    lines.append("=" * 80)
    
    if not aligned_segments:
        lines.append("No recognition results to compare.")
        return "\n".join(lines)
    
    for i, seg in enumerate(aligned_segments):
        timestamp = f"[{seg['start']:.2f}s - {seg['end']:.2f}s]"
        
        lines.append(f"\nSegment {i + 1}: {timestamp}")
        lines.append("-" * 60)
        
        if show_tokens_info and seg['tokens1'] and seg['tokens2']:
            max_tokens = max(len(seg['tokens1']), len(seg['tokens2']))
            lines.append(f"{'Token':<10} {'Model1':<20} {'Model2':<20}")
            lines.append("-" * 50)
            for j in range(max_tokens):
                token1 = seg['tokens1'][j] if j < len(seg['tokens1']) else ''
                token2 = seg['tokens2'][j] if j < len(seg['tokens2']) else ''
                lines.append(f"{j+1:<10} {str(token1):<20} {str(token2):<20}")
            lines.append("")
        
        lines.append(f"Model1: {seg['text1']}")
        lines.append(f"Model2: {seg['text2']}")
        
        if seg['text1'] != seg['text2']:
            lines.append("  [DIFFERENCE]")
    
    lines.append("=" * 80)
    lines.append("")
    
    return "\n".join(lines)


def format_output_json(audio_file: str, aligned_segments: List[dict]) -> str:
    """Format comparison results as JSON."""
    import json
    
    output = {
        'audio_file': audio_file,
        'segments': aligned_segments
    }
    
    return json.dumps(output, ensure_ascii=False, indent=2)


def format_output_csv(audio_file: str, aligned_segments: List[dict]) -> str:
    """Format comparison results as CSV."""
    import csv
    import io
    
    output = io.StringIO()
    writer = csv.writer(output)
    
    writer.writerow(['Audio File', 'Start (s)', 'End (s)', 'Model1 Text', 'Model2 Text'])
    
    for seg in aligned_segments:
        writer.writerow([
            audio_file,
            f"{seg['start']:.2f}",
            f"{seg['end']:.2f}",
            seg['text1'],
            seg['text2']
        ])
    
    return output.getvalue()


def main():
    args = get_args()
    
    print(f"Loading model 1: {args.model1}...")
    model1 = load_model(args.model1, device=args.device)
    model1.eval()
    
    print(f"Loading model 2: {args.model2}...")
    model2 = load_model(args.model2, device=args.device)
    model2.eval()
    
    audio_files = get_audio_files(args.audio_path)
    if not audio_files:
        print(f"No audio files found at {args.audio_path}")
        sys.exit(1)
    
    print(f"Found {len(audio_files)} audio files")
    
    all_outputs = []
    
    with torch.no_grad():
        for audio_file in audio_files:
            print(f"\nProcessing: {audio_file}")
            
            print(f"  Recognizing with model 1...")
            result1 = model1.transcribe(audio_file)
            processed1 = process_recognition_result(result1, model1)
            
            print(f"  Recognizing with model 2...")
            result2 = model2.transcribe(audio_file)
            processed2 = process_recognition_result(result2, model2)
            
            print(f"  Aligning results...")
            aligned_segments = align_results_by_time(processed1, processed2)
            
            if args.format == 'json':
                output = format_output_json(audio_file, aligned_segments)
            elif args.format == 'csv':
                output = format_output_csv(audio_file, aligned_segments)
            else:
                output = format_output_table(audio_file, aligned_segments,
                                              args.show_tokens_info)
            
            print(output)
            all_outputs.append(output)
    
    if args.output_file:
        print(f"\nSaving results to {args.output_file}...")
        with open(args.output_file, 'w', encoding='utf-8') as f:
            separator = "\n" + "=" * 80 + "\n\n" if args.format == 'table' else "\n"
            f.write(separator.join(all_outputs))
        print("Done!")


if __name__ == "__main__":
    main()
