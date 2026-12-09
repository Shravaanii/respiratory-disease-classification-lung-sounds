"""Interactive Plotly charts for lung sounds and model results."""
import librosa
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

def create_waveform_plot(audio_data, sample_rate, title="Audio Waveform"):
    """Create interactive waveform plot"""
    try:
        # Create time axis
        time = np.linspace(0, len(audio_data) / sample_rate, len(audio_data))
        
        # Create plotly figure
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=time,
            y=audio_data,
            mode='lines',
            name='Amplitude',
            line=dict(color='blue', width=1)
        ))
        
        fig.update_layout(
            title=f"Waveform: {title}",
            xaxis_title="Time (seconds)",
            yaxis_title="Amplitude",
            hovermode='x unified',
            template='plotly_white',
            height=400
        )
        
        return fig
        
    except Exception as e:
        print(f"Error creating waveform plot: {str(e)}")
        # Return empty figure
        fig = go.Figure()
        fig.update_layout(title=f"Error loading waveform: {str(e)}")
        return fig

def create_spectrogram_plot(audio_data, sample_rate, title="Spectrogram"):
    """Create interactive spectrogram plot"""
    try:
        # Compute spectrogram
        D = librosa.stft(audio_data)
        magnitude = np.abs(D)
        log_magnitude = librosa.amplitude_to_db(magnitude, ref=np.max)
        
        # Create time and frequency axes
        times = librosa.frames_to_time(np.arange(log_magnitude.shape[1]), sr=sample_rate)
        freqs = librosa.fft_frequencies(sr=sample_rate, n_fft=2048)  # librosa.stft default
        
        # Create plotly heatmap
        fig = go.Figure(data=go.Heatmap(
            z=log_magnitude,
            x=times,
            y=freqs,
            colorscale='viridis',
            colorbar=dict(title="dB"),
            hovertemplate='Time: %{x:.2f}s<br>Frequency: %{y:.0f}Hz<br>Magnitude: %{z:.1f}dB<extra></extra>'
        ))
        
        fig.update_layout(
            title=f"Spectrogram: {title}",
            xaxis_title="Time (seconds)",
            yaxis_title="Frequency (Hz)",
            template='plotly_white',
            height=500
        )
        
        return fig
        
    except Exception as e:
        print(f"Error creating spectrogram plot: {str(e)}")
        # Return empty figure
        fig = go.Figure()
        fig.update_layout(title=f"Error loading spectrogram: {str(e)}")
        return fig

def create_mel_spectrogram_plot(audio_data, sample_rate, title="Mel Spectrogram"):
    """Create mel-spectrogram plot"""
    try:
        # Compute mel-spectrogram
        mel_spec = librosa.feature.melspectrogram(
            y=audio_data, 
            sr=sample_rate,
            n_mels=128,
            fmax=sample_rate//2
        )
        
        # Convert to log scale
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        
        # Create time axis
        times = librosa.frames_to_time(np.arange(mel_spec_db.shape[1]), sr=sample_rate)
        
        # Create plotly heatmap
        fig = go.Figure(data=go.Heatmap(
            z=mel_spec_db,
            x=times,
            y=np.arange(mel_spec_db.shape[0]),
            colorscale='plasma',
            colorbar=dict(title="dB"),
            hovertemplate='Time: %{x:.2f}s<br>Mel Bin: %{y}<br>Power: %{z:.1f}dB<extra></extra>'
        ))
        
        fig.update_layout(
            title=f"Mel Spectrogram: {title}",
            xaxis_title="Time (seconds)",
            yaxis_title="Mel Frequency Bins",
            template='plotly_white',
            height=500
        )
        
        return fig
        
    except Exception as e:
        print(f"Error creating mel spectrogram plot: {str(e)}")
        # Return empty figure
        fig = go.Figure()
        fig.update_layout(title=f"Error loading mel spectrogram: {str(e)}")
        return fig

def create_confusion_matrix(y_true, y_pred, class_names=None):
    """Create confusion matrix heatmap"""
    try:
        from sklearn.metrics import confusion_matrix
        
        # Compute confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        
        # Use provided class names or default
        if class_names is None:
            class_names = [f"Class {i}" for i in range(cm.shape[0])]
        
        # Create heatmap
        fig = go.Figure(data=go.Heatmap(
            z=cm,
            x=class_names,
            y=class_names,
            colorscale='Blues',
            text=cm,
            texttemplate="%{text}",
            textfont={"size": 12},
            colorbar=dict(title="Count"),
            hovertemplate='Predicted: %{x}<br>Actual: %{y}<br>Count: %{z}<extra></extra>'
        ))
        
        fig.update_layout(
            title="Confusion Matrix",
            xaxis_title="Predicted Label",
            yaxis_title="True Label",
            template='plotly_white',
            height=500,
            width=500
        )
        
        return fig
        
    except Exception as e:
        print(f"Error creating confusion matrix: {str(e)}")
        # Return empty figure
        fig = go.Figure()
        fig.update_layout(title=f"Error creating confusion matrix: {str(e)}")
        return fig

def create_accuracy_plot(history_dict, title="Model Training History"):
    """Create training accuracy/loss plots"""
    try:
        # Create subplot with secondary y-axis
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=('Accuracy', 'Loss'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        epochs = list(range(1, len(history_dict.get('accuracy', [])) + 1))
        
        # Accuracy plot
        if 'accuracy' in history_dict:
            fig.add_trace(
                go.Scatter(x=epochs, y=history_dict['accuracy'], 
                          name='Training Accuracy', line=dict(color='blue')),
                row=1, col=1
            )
        
        if 'val_accuracy' in history_dict:
            fig.add_trace(
                go.Scatter(x=epochs, y=history_dict['val_accuracy'], 
                          name='Validation Accuracy', line=dict(color='red')),
                row=1, col=1
            )
        
        # Loss plot
        if 'loss' in history_dict:
            fig.add_trace(
                go.Scatter(x=epochs, y=history_dict['loss'], 
                          name='Training Loss', line=dict(color='green')),
                row=1, col=2
            )
        
        if 'val_loss' in history_dict:
            fig.add_trace(
                go.Scatter(x=epochs, y=history_dict['val_loss'], 
                          name='Validation Loss', line=dict(color='orange')),
                row=1, col=2
            )
        
        fig.update_xaxes(title_text="Epoch", row=1, col=1)
        fig.update_xaxes(title_text="Epoch", row=1, col=2)
        fig.update_yaxes(title_text="Accuracy", row=1, col=1)
        fig.update_yaxes(title_text="Loss", row=1, col=2)
        
        fig.update_layout(
            title=title,
            template='plotly_white',
            height=500,
            showlegend=True
        )
        
        return fig
        
    except Exception as e:
        print(f"Error creating accuracy plot: {str(e)}")
        # Return empty figure
        fig = go.Figure()
        fig.update_layout(title=f"Error creating accuracy plot: {str(e)}")
        return fig

def create_feature_importance_plot(feature_names, importance_scores, title="Feature Importance"):
    """Create feature importance bar plot"""
    try:
        # Sort features by importance
        sorted_indices = np.argsort(importance_scores)[::-1]
        sorted_names = [feature_names[i] for i in sorted_indices]
        sorted_scores = [importance_scores[i] for i in sorted_indices]
        
        # Take top 20 features for readability
        if len(sorted_names) > 20:
            sorted_names = sorted_names[:20]
            sorted_scores = sorted_scores[:20]
        
        fig = go.Figure(data=go.Bar(
            x=sorted_scores,
            y=sorted_names,
            orientation='h',
            marker=dict(color=sorted_scores, colorscale='viridis')
        ))
        
        fig.update_layout(
            title=title,
            xaxis_title="Importance Score",
            yaxis_title="Features",
            template='plotly_white',
            height=600
        )
        
        return fig
        
    except Exception as e:
        print(f"Error creating feature importance plot: {str(e)}")
        # Return empty figure
        fig = go.Figure()
        fig.update_layout(title=f"Error creating feature importance plot: {str(e)}")
        return fig

def create_class_distribution_plot(labels, title="Class Distribution"):
    """Create class distribution pie chart"""
    try:
        # Count labels
        unique_labels, counts = np.unique(labels, return_counts=True)
        
        fig = go.Figure(data=[go.Pie(
            labels=unique_labels, 
            values=counts,
            hole=0.3,
            textinfo='label+percent+value',
            marker=dict(colors=px.colors.qualitative.Set3)
        )])
        
        fig.update_layout(
            title=title,
            template='plotly_white',
            height=500
        )
        
        return fig
        
    except Exception as e:
        print(f"Error creating class distribution plot: {str(e)}")
        # Return empty figure
        fig = go.Figure()
        fig.update_layout(title=f"Error creating class distribution plot: {str(e)}")
        return fig

def create_audio_comparison_plot(audio_files, sample_rate, class_labels=None):
    """Create comparison plot of multiple audio waveforms"""
    try:
        fig = make_subplots(
            rows=len(audio_files), cols=1,
            shared_xaxes=True,
            vertical_spacing=0.02,
            subplot_titles=[f"Class: {label}" if class_labels and i < len(class_labels) 
                          else f"Audio {i+1}" for i, label in enumerate(class_labels or range(len(audio_files)))]
        )
        
        colors = px.colors.qualitative.Set1
        
        for i, audio_data in enumerate(audio_files):
            time = np.linspace(0, len(audio_data) / sample_rate, len(audio_data))
            
            fig.add_trace(
                go.Scatter(
                    x=time,
                    y=audio_data,
                    mode='lines',
                    name=f'Audio {i+1}',
                    line=dict(color=colors[i % len(colors)], width=1),
                    showlegend=False
                ),
                row=i+1, col=1
            )
        
        fig.update_xaxes(title_text="Time (seconds)", row=len(audio_files), col=1)
        fig.update_yaxes(title_text="Amplitude")
        
        fig.update_layout(
            title="Audio Waveform Comparison",
            template='plotly_white',
            height=200 * len(audio_files)
        )
        
        return fig
        
    except Exception as e:
        print(f"Error creating audio comparison plot: {str(e)}")
        # Return empty figure
        fig = go.Figure()
        fig.update_layout(title=f"Error creating audio comparison plot: {str(e)}")
        return fig