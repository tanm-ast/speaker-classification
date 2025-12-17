"""
Signal reconstruction from LPC Cepstrum coefficients

Mathematical background:
1. LPC Cepstrum coefficients (c) are obtained via:
   c = IFFT(log(|FFT(LPC coefficients)|))
   
2. To reconstruct, we reverse this process:
   - Convert cepstrum back to log-spectrum
   - Exponentiate to get magnitude spectrum
   - Use LPC synthesis to generate time-domain signal

Note: This is an approximation as phase information is lost in cepstral analysis
"""

import numpy as np
import scipy.signal as signal
from scipy.fft import fft, ifft, rfft, irfft
from typing import Tuple, Optional
import matplotlib.pyplot as plt
import soundfile as sf


class LPCCepstrumReconstructor:
    """Reconstruct audio signals from LPC Cepstrum coefficients"""
    
    def __init__(self, 
                 n_cepstrum: int = 12,
                 lpc_order: int = 12,
                 sampling_rate: float = 10.0,  # 0.1s per sample = 10 Hz
                 original_fs: int = 16000):     # Assumed original audio sample rate
        """
        Args:
            n_cepstrum: Number of cepstrum coefficients (12 in your data)
            lpc_order: Order of LPC analysis
            sampling_rate: Feature sampling rate (10 Hz = 1 sample per 0.1s)
            original_fs: Original audio sampling rate (16 kHz typical for speech)
        """
        self.n_cepstrum = n_cepstrum
        self.lpc_order = lpc_order
        self.sampling_rate = sampling_rate
        self.original_fs = original_fs
        self.frame_length = int(original_fs / sampling_rate)  # Samples per frame
    
    def cepstrum_to_lpc(self, cepstrum_coeffs: np.ndarray) -> np.ndarray:
        """
        Convert cepstrum coefficients to LPC coefficients
        
        Method 1: Recursive formula (Durbin's algorithm variant)
        c[n] relates to a[n] (LPC coefficients) via:
        c[n] = a[n] + sum_{k=1}^{n-1} (k/n) * c[k] * a[n-k]
        
        Args:
            cepstrum_coeffs: (n_cepstrum,) cepstrum coefficients
            
        Returns:
            lpc_coeffs: (lpc_order,) LPC coefficients
        """
        # Initialize LPC coefficients
        lpc_coeffs = np.zeros(self.lpc_order)
        
        # Recursive computation (simplified approach)
        # Note: This is an approximation - exact inverse depends on the original method
        for n in range(1, min(self.lpc_order, len(cepstrum_coeffs))):
            lpc_coeffs[n-1] = cepstrum_coeffs[n]
            
            # Apply recursive correction
            for k in range(1, n):
                lpc_coeffs[n-1] -= (k / n) * cepstrum_coeffs[k] * lpc_coeffs[n-k-1]
        
        return lpc_coeffs
    
    def cepstrum_to_spectrum(self, cepstrum_coeffs: np.ndarray, 
                            n_fft: int = 512) -> np.ndarray:
        """
        Convert cepstrum to magnitude spectrum
        
        The cepstrum is the inverse FFT of the log magnitude spectrum:
        c = IFFT(log|X|)
        
        To reverse: |X| = exp(FFT(c))
        
        Args:
            cepstrum_coeffs: (n_cepstrum,) cepstrum coefficients
            n_fft: FFT size
            
        Returns:
            magnitude_spectrum: (n_fft//2 + 1,) magnitude spectrum
        """
        # Pad cepstrum to FFT size
        cepstrum_padded = np.zeros(n_fft)
        cepstrum_padded[:len(cepstrum_coeffs)] = cepstrum_coeffs
        
        # Apply symmetry for real signal (cepstrum is symmetric)
        # Mirror the coefficients (excluding DC and Nyquist)
        if len(cepstrum_coeffs) > 1:
            cepstrum_padded[n_fft-len(cepstrum_coeffs)+1:n_fft] = \
                cepstrum_coeffs[-1:0:-1]
        
        # FFT to get log-spectrum
        log_spectrum = fft(cepstrum_padded)
        
        # Take real part and exponentiate to get magnitude
        magnitude_spectrum = np.exp(np.real(log_spectrum))
        
        # Return only positive frequencies
        return magnitude_spectrum[:n_fft//2 + 1]
    
    def lpc_synthesis(self, lpc_coeffs: np.ndarray, 
                     length: int,
                     gain: float = 1.0,
                     use_excitation: str = 'impulse') -> np.ndarray:
        """
        Synthesize audio using LPC coefficients
        
        LPC synthesis filter: H(z) = G / (1 - sum(a[k] * z^-k))
        
        Args:
            lpc_coeffs: LPC coefficients
            length: Number of samples to generate
            gain: Gain/energy of the signal
            use_excitation: 'impulse', 'noise', or 'pulse'
            
        Returns:
            synthesized_signal: Time-domain audio
        """
        # Create excitation signal
        if use_excitation == 'impulse':
            # Single impulse at start
            excitation = np.zeros(length)
            excitation[0] = gain
            
        elif use_excitation == 'noise':
            # White noise (for unvoiced speech)
            excitation = np.random.randn(length) * gain * 0.1
            
        elif use_excitation == 'pulse':
            # Periodic pulses (for voiced speech)
            pitch_period = 100  # ~160 Hz for typical male voice
            excitation = np.zeros(length)
            excitation[::pitch_period] = gain
        else:
            raise ValueError(f"Unknown excitation: {use_excitation}")
        
        # LPC synthesis: denominator of H(z) = 1 - sum(a[k] * z^-k)
        # We need to negate coefficients for lfilter
        a = np.concatenate([[1.0], -lpc_coeffs])
        b = [1.0]  # Numerator
        
        # Apply LPC synthesis filter
        synthesized = signal.lfilter(b, a, excitation)
        
        return synthesized
    
    def reconstruct_frame(self, 
                         cepstrum_coeffs: np.ndarray,
                         method: str = 'spectrum') -> np.ndarray:
        """
        Reconstruct audio frame from cepstrum coefficients
        
        Args:
            cepstrum_coeffs: (n_cepstrum,) coefficients for one frame
            method: 'spectrum' or 'lpc'
            
        Returns:
            audio_frame: Reconstructed audio samples
        """
        if method == 'spectrum':
            # Method 1: Use spectrum directly
            magnitude_spectrum = self.cepstrum_to_spectrum(
                cepstrum_coeffs, 
                n_fft=self.frame_length
            )
            
            # Create complex spectrum with minimum phase
            # (approximate since we lost phase information)
            phase = self._minimum_phase(magnitude_spectrum)
            complex_spectrum = magnitude_spectrum * np.exp(1j * phase)
            
            # IFFT to get time-domain signal
            audio_frame = irfft(complex_spectrum, n=self.frame_length)
            
        elif method == 'lpc':
            # Method 2: Convert to LPC and synthesize
            lpc_coeffs = self.cepstrum_to_lpc(cepstrum_coeffs)
            
            # Estimate gain from first cepstrum coefficient
            gain = np.exp(cepstrum_coeffs[0])
            
            # Synthesize using LPC
            audio_frame = self.lpc_synthesis(
                lpc_coeffs,
                self.frame_length,
                gain=gain,
                use_excitation='noise'  # Use noise for generic reconstruction
            )
            
        else:
            raise ValueError(f"Unknown method: {method}")
        
        return audio_frame
    
    def _minimum_phase(self, magnitude_spectrum: np.ndarray) -> np.ndarray:
        """
        Estimate minimum phase from magnitude spectrum
        Uses Hilbert transform approach
        
        Args:
            magnitude_spectrum: Magnitude spectrum
            
        Returns:
            phase: Minimum phase estimate
        """
        # Take log of magnitude
        log_mag = np.log(np.maximum(magnitude_spectrum, 1e-10))
        
        # Create full spectrum (mirror for negative frequencies)
        n = len(magnitude_spectrum)
        full_log_mag = np.concatenate([
            log_mag,
            log_mag[-2:0:-1]
        ])
        
        # Apply Hilbert transform in frequency domain
        # This gives the minimum phase
        cepstrum = ifft(full_log_mag)
        
        # Zero out negative quefrencies (causality)
        cepstrum[n:] = 0
        cepstrum[1:n-1] *= 2  # Double positive quefrencies
        
        # FFT back to get complex spectrum
        complex_log = fft(cepstrum)
        
        # Extract phase
        phase = np.imag(complex_log[:n])
        
        return phase
    
    def reconstruct_utterance(self,
                             cepstrum_sequence: np.ndarray,
                             method: str = 'spectrum',
                             overlap: float = 0.5) -> Tuple[np.ndarray, int]:
        """
        Reconstruct complete utterance from sequence of cepstrum frames
        
        Args:
            cepstrum_sequence: (n_frames, n_cepstrum) coefficients
            method: Reconstruction method
            overlap: Frame overlap ratio (0.5 = 50% overlap)
            
        Returns:
            audio: Reconstructed audio signal
            sample_rate: Sample rate of audio
        """
        n_frames = cepstrum_sequence.shape[0]
        hop_length = int(self.frame_length * (1 - overlap))
        
        # Calculate total length
        total_length = (n_frames - 1) * hop_length + self.frame_length
        audio = np.zeros(total_length)
        window_sum = np.zeros(total_length)
        
        # Hanning window for smooth overlap-add
        window = np.hanning(self.frame_length)
        
        # Reconstruct each frame
        for i, frame_cepstrum in enumerate(cepstrum_sequence):
            # Reconstruct frame
            frame_audio = self.reconstruct_frame(frame_cepstrum, method=method)
            
            # Apply window
            windowed_frame = frame_audio * window
            
            # Overlap-add
            start = i * hop_length
            end = start + self.frame_length
            
            audio[start:end] += windowed_frame
            window_sum[start:end] += window
        
        # Normalize by window sum (avoid divide by zero)
        window_sum = np.maximum(window_sum, 1e-10)
        audio = audio / window_sum
        
        # Normalize amplitude
        audio = audio / (np.max(np.abs(audio)) + 1e-10)
        audio = audio * 0.9  # Scale to -0.9 to 0.9
        
        return audio, self.original_fs
    
    def visualize_reconstruction(self,
                                cepstrum_sequence: np.ndarray,
                                reconstructed_audio: np.ndarray,
                                save_path: Optional[str] = None):
        """
        Visualize the reconstruction process
        
        Args:
            cepstrum_sequence: Original cepstrum coefficients
            reconstructed_audio: Reconstructed audio
            save_path: Path to save figure
        """
        fig, axes = plt.subplots(4, 1, figsize=(14, 10))
        
        # 1. Cepstrum coefficients over time
        ax = axes[0]
        im = ax.imshow(cepstrum_sequence.T, aspect='auto', origin='lower',
                      cmap='viridis', interpolation='nearest')
        ax.set_xlabel('Frame Index')
        ax.set_ylabel('Cepstrum Coefficient')
        ax.set_title('LPC Cepstrum Coefficients')
        plt.colorbar(im, ax=ax)
        
        # 2. First few coefficients over time
        ax = axes[1]
        time_frames = np.arange(len(cepstrum_sequence)) * 0.1  # 0.1s per frame
        for i in range(min(3, cepstrum_sequence.shape[1])):
            ax.plot(time_frames, cepstrum_sequence[:, i], 
                   label=f'C{i}', alpha=0.7)
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Coefficient Value')
        ax.set_title('First 3 Cepstrum Coefficients Over Time')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 3. Reconstructed waveform
        ax = axes[2]
        time_audio = np.arange(len(reconstructed_audio)) / self.original_fs
        ax.plot(time_audio, reconstructed_audio, linewidth=0.5)
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Amplitude')
        ax.set_title('Reconstructed Audio Waveform')
        ax.grid(True, alpha=0.3)
        
        # 4. Spectrogram of reconstructed audio
        ax = axes[3]
        f, t, Sxx = signal.spectrogram(reconstructed_audio, 
                                       fs=self.original_fs,
                                       nperseg=512)
        im = ax.pcolormesh(t, f, 10 * np.log10(Sxx + 1e-10), 
                          shading='gouraud', cmap='viridis')
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Frequency (Hz)')
        ax.set_title('Spectrogram of Reconstructed Audio')
        ax.set_ylim([0, 4000])  # Focus on speech frequencies
        plt.colorbar(im, ax=ax, label='Power (dB)')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Visualization saved to {save_path}")
        else:
            plt.show()
        
        plt.close()


def reconstruct_from_data_file(data_path: str,
                               block_idx: int = 0,
                               output_dir: str = 'outputs/reconstructions',
                               method: str = 'spectrum'):
    """
    Load data and reconstruct audio from a specific block
    
    Args:
        data_path: Path to data file (e.g., 'data/train.txt')
        block_idx: Which block to reconstruct
        output_dir: Where to save outputs
        method: Reconstruction method ('spectrum' or 'lpc')
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\n{'='*60}")
    print("LPC CEPSTRUM SIGNAL RECONSTRUCTION")
    print(f"{'='*60}")
    print(f"Data file: {data_path}")
    print(f"Block index: {block_idx}")
    print(f"Method: {method}")
    print()
    
    # Load data
    from src.data_loader import SpeakerDataModule
    
    data_module = SpeakerDataModule(
        train_path=data_path,
        test_path='data/test.txt',
        labels_path='data/train_block_labels.txt',
        batch_size=1
    )
    data_module.setup()
    
    # Get the block
    all_blocks = data_module.train_blocks + data_module.val_blocks
    
    if block_idx >= len(all_blocks):
        print(f"Error: Block {block_idx} not found (max: {len(all_blocks)-1})")
        return
    
    cepstrum_sequence = all_blocks[block_idx]
    
    print(f"Block shape: {cepstrum_sequence.shape}")
    print(f"Duration: {cepstrum_sequence.shape[0] * 0.1:.1f} seconds")
    print(f"Frames: {cepstrum_sequence.shape[0]}")
    print()
    
    # Create reconstructor
    reconstructor = LPCCepstrumReconstructor(
        n_cepstrum=12,
        lpc_order=12,
        sampling_rate=10.0,
        original_fs=16000
    )
    
    # Reconstruct audio
    print("Reconstructing audio...")
    audio, sample_rate = reconstructor.reconstruct_utterance(
        cepstrum_sequence,
        method=method,
        overlap=0.5
    )
    
    print(f"✓ Reconstructed {len(audio)} audio samples")
    print(f"  Sample rate: {sample_rate} Hz")
    print(f"  Duration: {len(audio) / sample_rate:.3f} seconds")
    print()
    
    # Save audio
    audio_path = f"{output_dir}/block_{block_idx}_{method}.wav"
    sf.write(audio_path, audio, sample_rate)
    print(f"✓ Audio saved to {audio_path}")
    
    # Visualize
    viz_path = f"{output_dir}/block_{block_idx}_{method}_visualization.png"
    reconstructor.visualize_reconstruction(
        cepstrum_sequence,
        audio,
        save_path=viz_path
    )
    
    print(f"\n{'='*60}")
    print("RECONSTRUCTION COMPLETE")
    print(f"{'='*60}")
    print(f"Files saved in: {output_dir}/")
    print(f"  - Audio: {audio_path}")
    print(f"  - Visualization: {viz_path}")
    print(f"{'='*60}\n")
    
    return audio, sample_rate


def compare_reconstruction_methods(data_path: str,
                                  block_idx: int = 0,
                                  output_dir: str = 'outputs/reconstructions'):
    """
    Compare different reconstruction methods
    """
    print(f"\n{'='*60}")
    print("COMPARING RECONSTRUCTION METHODS")
    print(f"{'='*60}\n")
    
    methods = ['spectrum', 'lpc']
    
    for method in methods:
        print(f"\n--- Method: {method.upper()} ---")
        reconstruct_from_data_file(
            data_path,
            block_idx,
            output_dir,
            method=method
        )


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Reconstruct audio from LPC Cepstrum coefficients'
    )
    parser.add_argument(
        '--data-path',
        type=str,
        default='data/train.txt',
        help='Path to data file'
    )
    parser.add_argument(
        '--block-idx',
        type=int,
        default=0,
        help='Which block to reconstruct'
    )
    parser.add_argument(
        '--method',
        type=str,
        choices=['spectrum', 'lpc', 'both'],
        default='both',
        help='Reconstruction method'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='outputs/reconstructions',
        help='Output directory'
    )
    
    args = parser.parse_args()
    
    if args.method == 'both':
        compare_reconstruction_methods(
            args.data_path,
            args.block_idx,
            args.output_dir
        )
    else:
        reconstruct_from_data_file(
            args.data_path,
            args.block_idx,
            args.output_dir,
            args.method
        )