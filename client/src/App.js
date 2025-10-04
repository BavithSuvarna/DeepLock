import React, { useState, useCallback } from "react";
import axios from "axios";
import { useDropzone } from "react-dropzone"; // You may need to install this: npm install react-dropzone

// Simple SVG icon components for a cleaner look
const UploadIcon = () => (
  <svg className="w-12 h-12 mx-auto text-gray-400" fill="none" stroke="currentColor" viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" d="M7 16a4 4 0 01-4-4V7a4 4 0 014-4h1.586a1 1 0 01.707.293l2.414 2.414a1 1 0 00.707.293H13a4 4 0 014 4v5a4 4 0 01-4 4H7z"></path></svg>
);

const LoadingSpinner = () => (
    <div className="border-4 border-gray-400 border-t-purple-500 rounded-full w-8 h-8 animate-spin"></div>
);


function App() {
  const [file, setFile] = useState(null);
  const [type, setType] = useState("image"); // Default to video as in your screenshot
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);

  // This logic remains exactly the same
  const handleTypeChange = (e) => setType(e.target.value);

  const handleSubmit = async () => {
    if (!file) return alert("Please select a file.");

    const formData = new FormData();
    formData.append("file", file);
    formData.append("type", type);

    setLoading(true);
    setResult(null);

    try {
      const response = await axios.post("http://127.0.0.1:5000/predict", formData, {
        headers: { "Content-Type": "multipart/form-data" },
      });
      setResult(response.data);
    } catch (err) {
      console.error(err);
      alert("Error: " + (err.response?.data?.error || err.message));
    } finally {
      setLoading(false);
    }
  };

  // react-dropzone hook for drag-and-drop functionality
  const onDrop = useCallback((acceptedFiles) => {
    if (acceptedFiles.length > 0) {
      setFile(acceptedFiles[0]);
      setResult(null); // Clear previous result on new file drop
    }
  }, []);

  const { getRootProps, getInputProps, isDragActive } = useDropzone({ onDrop });

  // Dynamic file input accept attribute based on selected type
  const getFileAccept = () => {
    switch (type) {
      case "audio": return { 'audio/*': [] };
      case "video": return { 'video/*': [] };
      case "signature":
      case "image":
        return { 'image/*': ['.jpeg', '.png', '.jpg'] };
      default:
        return {};
    }
  };

  return (
    <div className="min-h-screen text-gray-100 flex flex-col items-center justify-center p-4 font-sans">
      <div className="w-full max-w-2xl">
        {/* Header Section */}
        <header className="text-center mb-8">
            <h1 className="text-5xl font-extrabold text-white">
                Deep<span className="text-transparent bg-clip-text bg-gradient-to-r from-purple-400 to-pink-600">Lock</span>
            </h1>
            <p className="text-gray-400 mt-2">Verifying Reality, Unmasking Deception.</p>
        </header>

        {/* Main Application Card */}
      <main className="backdrop-blur-lg rounded-3xl p-6 md:p-8 shadow-2xl bg-slate-900/60">

            <div className="space-y-6">
                 {/* File Type Selector */}
                <div>
                    <label htmlFor="type-select" className="block text-sm font-medium text-gray-300 mb-2">
                        Select Analysis Type
                    </label>
                    <select
                        id="type-select"
                        value={type}
                        onChange={handleTypeChange}
                        className="w-full bg-gray-700 border border-gray-600 rounded-lg p-3 text-white focus:ring-2 focus:ring-purple-500 focus:border-purple-500 transition"
                    >
                        <option value="image">Image DeepFake</option>
                        <option value="signature">Signature Forgery</option>
                        <option value="audio">Audio DeepFake</option>
                        <option value="video">Video DeepFake</option>
                    </select>
                </div>

                {/* File Dropzone */}
                <div
                    {...getRootProps()}
                    className={`border-2 border-dashed rounded-xl p-12 text-center cursor-pointer transition-colors ${isDragActive ? 'border-purple-500 bg-gray-700' : 'border-gray-60 hover:border-gray-500'}`}
                >
                    <input {...getInputProps()} accept={Object.keys(getFileAccept()).join(',')} />
                    <UploadIcon />
                    {file ? (
                        <p className="mt-2 text-green-400">{file.name}</p>
                    ) : (
                        <p className="mt-2 text-gray-400">
                            {isDragActive ? "Drop the file here..." : "Drag & drop a file, or click to select"}
                        </p>
                    )}
                </div>

                 {/* Submission Button */}
                <button
                    onClick={handleSubmit}
                    disabled={!file || loading}
                    className="w-full bg-gradient-to-r from-purple-600 to-pink-600 text-white font-bold py-3 px-4 rounded-lg transition duration-300 ease-in-out hover:opacity-90 disabled:opacity-50 disabled:cursor-not-allowed flex items-center justify-center"
                >
                    {loading ? <LoadingSpinner /> : 'Analyze Now'}
                </button>
            </div>

            {/* Result Display Section */}
            {result && (
                <div className={`mt-8 p-6 border rounded-lg text-left animate-fade-in-up ${result.label === 'Fake' || result.label === 'Forged' ? 'border-red-500 bg-red-900 bg-opacity-20' : 'border-green-500 bg-green-900 bg-opacity-20'}`}>
                    <h2 className="text-xl font-semibold mb-4 text-white">Analysis Result</h2>
                    <div className="space-y-3">
                        <p><span className="font-semibold text-gray-400">Task:</span> {result.task}</p>
                        <p><span className="font-semibold text-gray-400">Prediction:</span>
                            <span className={`ml-2 font-bold ${result.label === 'Fake' || result.label === 'Forged' ? 'text-red-400' : 'text-green-400'}`}>
                                {result.label}
                            </span>
                        </p>
                        {/* <p><span className="font-semibold text-gray-400">Confidence:</span>
                            <span className="ml-2 font-bold text-white">{result.confidence}%</span>
                        </p> */}
                    </div>
                </div>
            )}
        </main>
      </div>
    </div>
  );
}

export default App;