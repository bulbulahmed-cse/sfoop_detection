import 'dart:async';
import 'dart:io';
import 'dart:math';
import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:camera/camera.dart';
import 'package:google_mlkit_face_detection/google_mlkit_face_detection.dart';
import 'package:flutter_liveness/flutter_liveness.dart';
import 'package:image/image.dart' as img;

List<CameraDescription> cameras = [];

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  cameras = await availableCameras();
  runApp(const MyApp());
}

class MyApp extends StatelessWidget {
  const MyApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Face Liveness Verification',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        primarySwatch: Colors.blue,
        useMaterial3: true,
      ),
      home: const FaceLivenessPage(),
    );
  }
}

class FaceLivenessPage extends StatefulWidget {
  const FaceLivenessPage({super.key});

  @override
  State<FaceLivenessPage> createState() => _FaceLivenessPageState();
}

class _FaceLivenessPageState extends State<FaceLivenessPage> {
  CameraController? _cameraController;
  bool _isCameraReady = false;
  bool _isProcessing = false;
  String _statusMessage = 'Initializing...';
  String _challengeMessage = '';
  String _debugInfo = '';

  late FaceDetector _faceDetector;
  FlutterLiveness? _livenessDetector;

  final List<Map<String, dynamic>> _challenges = [
    {'id': 'turn_left', 'name': 'Turn Head Left', 'instruction': 'Slowly turn your head LEFT'},
    {'id': 'turn_right', 'name': 'Turn Head Right', 'instruction': 'Slowly turn your head RIGHT'},
    {'id': 'blink', 'name': 'Blink Eyes', 'instruction': 'BLINK your eyes naturally'},
    {'id': 'smile', 'name': 'Smile', 'instruction': 'Give us a SMILE'},
  ];

  int _currentChallengeIndex = 0;
  bool _allChallengesComplete = false;
  Map<String, dynamic> _baselineValues = {};
  int _successCount = 0;
  final int _requiredSuccessCount = 3;
  final int _maxChallenges = 4;

  List<double> _recentHeadYValues = [];
  List<double> _recentEyeOpenValues = [];

  @override
  void initState() {
    super.initState();
    _initializeFaceDetection();
    _initializeLiveness();
    _initializeCamera();
  }

  void _initializeFaceDetection() {
    _faceDetector = FaceDetector(
      options: FaceDetectorOptions(
        enableContours: false,
        enableClassification: true,
        enableLandmarks: false,
        enableTracking: true,
        minFaceSize: 0.25,
        performanceMode: FaceDetectorMode.accurate,
      ),
    );
  }

  Future<void> _initializeLiveness() async {
    try {
      _livenessDetector = await FlutterLiveness.create();
      debugPrint('Liveness detector initialized');
    } catch (e) {
      debugPrint('Failed to initialize liveness detector: $e');
      _statusMessage = 'Liveness detection unavailable';
    }
  }

  Future<void> _initializeCamera() async {
    try {
      if (cameras.isEmpty) {
        throw Exception('No cameras found');
      }

      final frontCamera = cameras.firstWhere(
            (camera) => camera.lensDirection == CameraLensDirection.front,
        orElse: () => cameras.first,
      );

      _cameraController = CameraController(
        frontCamera,
        ResolutionPreset.medium,
        imageFormatGroup: Platform.isAndroid
            ? ImageFormatGroup.nv21
            : ImageFormatGroup.bgra8888,
        enableAudio: false,
      );

      await _cameraController!.initialize();

      if (mounted) {
        setState(() {
          _isCameraReady = true;
          _statusMessage = 'Ready - Position your face';
        });
      }

      await _cameraController!.startImageStream(_processCameraFrame);

    } catch (e) {
      debugPrint('Camera initialization error: $e');
      if (mounted) {
        setState(() {
          _statusMessage = 'Camera error: ${e.toString()}';
        });
      }
    }
  }

  Future<void> _processCameraFrame(CameraImage image) async {
    if (_isProcessing || !_isCameraReady || _allChallengesComplete) {
      return;
    }

    _isProcessing = true;

    try {
      final inputImage = _convertCameraImageToInputImage(image);
      final faces = await _faceDetector.processImage(inputImage);

      if (faces.isEmpty) {
        if (mounted) {
          setState(() {
            _statusMessage = 'No face detected';
            _debugInfo = 'Move face into frame';
          });
        }
        _isProcessing = false;
        return;
      }

      final face = faces.first;
      final faceData = _extractFaceData(face);

      // Update debug info
      if (mounted) {
        setState(() {
          _debugInfo = '''
Yaw: ${faceData['headEulerAngleY']?.toStringAsFixed(1) ?? 'N/A'}
Left Eye: ${faceData['leftEyeOpenProbability']?.toStringAsFixed(2) ?? 'N/A'}
Right Eye: ${faceData['rightEyeOpenProbability']?.toStringAsFixed(2) ?? 'N/A'}
Smile: ${faceData['smilingProbability']?.toStringAsFixed(2) ?? 'N/A'}
''';
        });
      }

      // Check liveness using flutter_liveness if available
      if (_livenessDetector != null) {
        try {
          final croppedImage = await _cropFaceImage(image, face.boundingBox);
          if (croppedImage != null) {
            final livenessResult = await _livenessDetector!.analyze(croppedImage);

            if (!livenessResult.isLive || livenessResult.score==1) {
              if (mounted) {
                setState(() {
                  _statusMessage = '⚠️ Please ensure you are a real person';
                });
              }
              _isProcessing = false;
              return;
            }
          }
        } catch (e) {
          debugPrint('Liveness check error: $e');
        }
      }

      // Process challenge
      await _processChallenge(faceData);

    } catch (e) {
      debugPrint('Frame processing error: $e');
    }

    _isProcessing = false;
  }

  InputImage _convertCameraImageToInputImage(CameraImage image) {
    final WriteBuffer buffer = WriteBuffer();

    for (final Plane plane in image.planes) {
      buffer.putUint8List(plane.bytes);
    }

    final bytes = buffer.done().buffer.asUint8List();

    // Determine rotation
    InputImageRotation rotation = InputImageRotation.rotation0deg;
    if (Platform.isAndroid) {
      final sensorOrientation = _cameraController?.description.sensorOrientation ?? 0;
      if (sensorOrientation == 90) {
        rotation = InputImageRotation.rotation90deg;
      } else if (sensorOrientation == 180) {
        rotation = InputImageRotation.rotation180deg;
      } else if (sensorOrientation == 270) {
        rotation = InputImageRotation.rotation270deg;
      }
    } else if (Platform.isIOS) {
      rotation = InputImageRotation.rotation90deg;
    }

    // Determine format
    final format = Platform.isAndroid
        ? InputImageFormat.nv21
        : InputImageFormat.bgra8888;

    return InputImage.fromBytes(
      bytes: bytes,
      metadata: InputImageMetadata(
        size: Size(image.width.toDouble(), image.height.toDouble()),
        rotation: rotation,
        format: format,
        bytesPerRow: image.planes.first.bytesPerRow,
      ),
    );
  }

  Map<String, dynamic> _extractFaceData(Face face) {
    return {
      'headEulerAngleY': face.headEulerAngleY ?? 0.0,
      'leftEyeOpenProbability': face.leftEyeOpenProbability ?? 1.0,
      'rightEyeOpenProbability': face.rightEyeOpenProbability ?? 1.0,
      'smilingProbability': face.smilingProbability ?? 0.0,
      'boundingBox': face.boundingBox,
      'trackingId': face.trackingId,
    };
  }

  Future<img.Image?> _cropFaceImage(CameraImage cameraImage, Rect boundingBox) async {
    try {
      // Convert CameraImage to img.Image
      final width = cameraImage.width;
      final height = cameraImage.height;

      // Create an image from bytes (format depends on platform)
      img.Image? image;
      if (Platform.isAndroid) {
        // For Android (NV21 format)
        final yPlane = cameraImage.planes[0];
        final uvPlane = cameraImage.planes[1];

        image = img.Image(width: width, height: height);

        // Convert NV21 to RGB (simplified - for real use, implement proper NV21 to RGB conversion)
        // This is a placeholder - you may need proper conversion
        for (int y = 0; y < height; y++) {
          for (int x = 0; x < width; x++) {
            final yIndex = y * yPlane.bytesPerRow + x;
            final yValue = yPlane.bytes[yIndex];

            // Simplified conversion - not accurate for production
            image.setPixelRgb(x, y, yValue, yValue, yValue);
          }
        }
      } else {
        // For iOS (BGRA format)
        final plane = cameraImage.planes[0];
        image = img.Image.fromBytes(
          width: width,
          height: height,
          bytes: plane.bytes.buffer,
          numChannels: 4,
        );
      }

      if (image == null) return null;

      // Ensure bounding box is within image bounds
      final x = boundingBox.left.toInt().clamp(0, width - 1);
      final y = boundingBox.top.toInt().clamp(0, height - 1);
      final w = boundingBox.width.toInt().clamp(1, width - x);
      final h = boundingBox.height.toInt().clamp(1, height - y);

      // Crop the image
      return img.copyCrop(image, x: x, y: y, width: w, height: h);

    } catch (e) {
      debugPrint('Image cropping error: $e');
      return null;
    }
  }

  Future<void> _processChallenge(Map<String, dynamic> faceData) async {
    if (_currentChallengeIndex >= _challenges.length) {
      return;
    }

    final challenge = _challenges[_currentChallengeIndex];
    final challengeId = challenge['id'];

    // Set baseline on first frame
    if (_baselineValues.isEmpty) {
      _baselineValues = {
        'headEulerAngleY': faceData['headEulerAngleY'] ?? 0.0,
        'leftEyeOpenProbability': faceData['leftEyeOpenProbability'] ?? 1.0,
        'rightEyeOpenProbability': faceData['rightEyeOpenProbability'] ?? 1.0,
        'smilingProbability': faceData['smilingProbability'] ?? 0.0,
      };

      if (mounted) {
        setState(() {
          _challengeMessage = challenge['instruction'];
          _statusMessage = 'Ready - ${challenge['instruction']}';
        });
      }
      return;
    }

    bool challengeCompleted = false;

    switch (challengeId) {
      case 'turn_left':
        final currentYaw = faceData['headEulerAngleY'] ?? 0.0;
        final baselineYaw = _baselineValues['headEulerAngleY'] ?? 0.0;
        challengeCompleted = (currentYaw - baselineYaw) > 15.0;
        break;

      case 'turn_right':
        final currentYaw = faceData['headEulerAngleY'] ?? 0.0;
        final baselineYaw = _baselineValues['headEulerAngleY'] ?? 0.0;
        challengeCompleted = (currentYaw - baselineYaw) < -15.0;
        break;

      case 'blink':
        final leftEye = faceData['leftEyeOpenProbability'] ?? 1.0;
        final rightEye = faceData['rightEyeOpenProbability'] ?? 1.0;
        challengeCompleted = leftEye < 0.3 && rightEye < 0.3;
        break;

      case 'smile':
        final smileProb = faceData['smilingProbability'] ?? 0.0;
        challengeCompleted = smileProb > 0.6;
        break;
    }

    if (challengeCompleted) {
      _successCount++;

      if (mounted) {
        setState(() {
          _statusMessage = '✓ Detected (${_successCount}/$_requiredSuccessCount)';
        });
      }

      if (_successCount >= _requiredSuccessCount) {
        await _completeCurrentChallenge();
      }
    } else {
      // Reset success count if action not maintained
      if (_successCount > 0) {
        _successCount = max(0, _successCount - 1);
      }
    }
  }

  Future<void> _completeCurrentChallenge() async {
    _successCount = 0;
    _baselineValues.clear();

    if (_currentChallengeIndex < _challenges.length - 1) {
      _currentChallengeIndex++;

      if (mounted) {
        setState(() {
          _statusMessage = 'Challenge completed! Next: ${_challenges[_currentChallengeIndex]['name']}';
          _challengeMessage = _challenges[_currentChallengeIndex]['instruction'];
        });
      }

      // Brief pause before next challenge
      await Future.delayed(const Duration(milliseconds: 800));

    } else {
      _allChallengesComplete = true;

      if (mounted) {
        setState(() {
          _statusMessage = '✅ All challenges completed!';
          _challengeMessage = 'Verification Successful!';
        });
      }
    }
  }

  void _resetVerification() {
    _currentChallengeIndex = 0;
    _allChallengesComplete = false;
    _baselineValues.clear();
    _successCount = 0;

    // Shuffle challenges for security
    _challenges.shuffle(Random());

    if (mounted) {
      setState(() {
        _statusMessage = 'Ready - Position your face';
        _challengeMessage = _challenges[0]['instruction'];
        _debugInfo = '';
      });
    }
  }

  @override
  void dispose() {
    _cameraController?.dispose();
    _faceDetector.close();
    _livenessDetector?.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: Colors.black,
      body: SafeArea(
        child: Column(
          children: [
            // App Bar
            Container(
              padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 12),
              color: Colors.blue[900],
              child: Row(
                children: [
                  const Icon(Icons.face_retouching_natural, color: Colors.white),
                  const SizedBox(width: 12),
                  const Expanded(
                    child: Text(
                      'Face Liveness Verification',
                      style: TextStyle(
                        color: Colors.white,
                        fontSize: 18,
                        fontWeight: FontWeight.bold,
                      ),
                    ),
                  ),
                  IconButton(
                    onPressed: _resetVerification,
                    icon: const Icon(Icons.refresh, color: Colors.white),
                    tooltip: 'Restart',
                  ),
                ],
              ),
            ),

            // Camera Preview Area
            Expanded(
              child: Stack(
                alignment: Alignment.center,
                children: [
                  // Camera Preview
                  if (_isCameraReady && _cameraController != null)
                    CameraPreview(_cameraController!)
                  else
                    Container(
                      color: Colors.black,
                      child: Center(
                        child: Column(
                          mainAxisAlignment: MainAxisAlignment.center,
                          children: [
                            const CircularProgressIndicator(color: Colors.white),
                            const SizedBox(height: 20),
                            Text(
                              _statusMessage,
                              style: const TextStyle(color: Colors.white),
                              textAlign: TextAlign.center,
                            ),
                          ],
                        ),
                      ),
                    ),

                  // Face Guide Overlay
                  if (_isCameraReady)
                    Container(
                      width: 280,
                      height: 380,
                      decoration: BoxDecoration(
                        borderRadius: BorderRadius.circular(20),
                        border: Border.all(
                          color: _allChallengesComplete
                              ? Colors.green
                              : Colors.blue.withOpacity(0.8),
                          width: 4,
                        ),
                      ),
                    ),

                  // Challenge Instructions
                  if (_challengeMessage.isNotEmpty && !_allChallengesComplete)
                    Positioned(
                      top: 30,
                      left: 20,
                      right: 20,
                      child: Container(
                        padding: const EdgeInsets.all(16),
                        decoration: BoxDecoration(
                          color: Colors.black.withOpacity(0.7),
                          borderRadius: BorderRadius.circular(12),
                          border: Border.all(color: Colors.blue, width: 2),
                        ),
                        child: Column(
                          children: [
                            Text(
                              _challengeMessage,
                              style: const TextStyle(
                                color: Colors.white,
                                fontSize: 22,
                                fontWeight: FontWeight.bold,
                              ),
                              textAlign: TextAlign.center,
                            ),
                            const SizedBox(height: 8),
                            LinearProgressIndicator(
                              value: _currentChallengeIndex / _challenges.length,
                              backgroundColor: Colors.grey[800],
                              color: Colors.blue,
                              minHeight: 6,
                            ),
                            const SizedBox(height: 8),
                            Text(
                              'Step ${_currentChallengeIndex + 1} of ${_challenges.length}',
                              style: TextStyle(
                                color: Colors.white.withOpacity(0.9),
                                fontSize: 14,
                              ),
                            ),
                          ],
                        ),
                      ),
                    ),

                  // Debug Info (optional)
                  if (_debugInfo.isNotEmpty && !kReleaseMode)
                    Positioned(
                      bottom: 100,
                      left: 10,
                      child: Container(
                        padding: const EdgeInsets.all(8),
                        decoration: BoxDecoration(
                          color: Colors.black.withOpacity(0.6),
                          borderRadius: BorderRadius.circular(8),
                        ),
                        child: Text(
                          _debugInfo,
                          style: const TextStyle(
                            color: Colors.white,
                            fontSize: 12,
                            fontFamily: 'monospace',
                          ),
                        ),
                      ),
                    ),

                  // Success Overlay
                  if (_allChallengesComplete)
                    Positioned.fill(
                      child: Container(
                        color: Colors.black.withOpacity(0.8),
                        child: Center(
                          child: Column(
                            mainAxisAlignment: MainAxisAlignment.center,
                            children: [
                              const Icon(
                                Icons.verified,
                                size: 80,
                                color: Colors.green,
                              ),
                              const SizedBox(height: 20),
                              const Text(
                                '✅ VERIFIED',
                                style: TextStyle(
                                  color: Colors.white,
                                  fontSize: 32,
                                  fontWeight: FontWeight.bold,
                                ),
                              ),
                              const SizedBox(height: 10),
                              Text(
                                _statusMessage,
                                style: const TextStyle(
                                  color: Colors.white,
                                  fontSize: 18,
                                ),
                              ),
                              const SizedBox(height: 30),
                              ElevatedButton.icon(
                                onPressed: _resetVerification,
                                icon: const Icon(Icons.refresh),
                                label: const Text('Verify Again'),
                                style: ElevatedButton.styleFrom(
                                  backgroundColor: Colors.blue,
                                  foregroundColor: Colors.white,
                                  padding: const EdgeInsets.symmetric(
                                    horizontal: 24,
                                    vertical: 14,
                                  ),
                                  shape: RoundedRectangleBorder(
                                    borderRadius: BorderRadius.circular(10),
                                  ),
                                ),
                              ),
                            ],
                          ),
                        ),
                      ),
                    ),
                ],
              ),
            ),

            // Status Bar
            Container(
              padding: const EdgeInsets.all(16),
              color: Colors.grey[900],
              child: Row(
                children: [
                  Icon(
                    _allChallengesComplete
                        ? Icons.verified_outlined
                        : Icons.face_unlock_outlined,
                    color: _allChallengesComplete ? Colors.green : Colors.blue,
                    size: 24,
                  ),
                  const SizedBox(width: 12),
                  Expanded(
                    child: Text(
                      _statusMessage,
                      style: TextStyle(
                        color: _allChallengesComplete ? Colors.green : Colors.white,
                        fontSize: 16,
                        fontWeight: FontWeight.w500,
                      ),
                    ),
                  ),
                  if (!_allChallengesComplete)
                    Text(
                      '${_currentChallengeIndex + 1}/$_maxChallenges',
                      style: const TextStyle(
                        color: Colors.white70,
                        fontSize: 14,
                      ),
                    ),
                ],
              ),
            ),
          ],
        ),
      ),
    );
  }
}