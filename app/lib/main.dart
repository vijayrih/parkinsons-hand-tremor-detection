import 'dart:io';
import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';
import 'package:http/http.dart' as http;
import 'dart:convert';
import 'package:video_player/video_player.dart';

void main() {
  runApp(MyApp());
}

class MyApp extends StatelessWidget {
  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Video App',
      theme: ThemeData(
        primarySwatch: Colors.blue,
      ),
      home: VideoRecorderScreen(),
    );
  }
}

class VideoRecorderScreen extends StatefulWidget {
  @override
  _VideoRecorderScreenState createState() => _VideoRecorderScreenState();
}

class _VideoRecorderScreenState extends State<VideoRecorderScreen> {
  File? _video;
  String _prediction = '';

  final ImagePicker _picker = ImagePicker();
  late VideoPlayerController _controller;

  Future<void> _recordVideo() async {
    final XFile? video = await _picker.pickVideo(
      source: ImageSource.camera,
      maxDuration: Duration(seconds: 30),
    );

    if (video != null) {
      setState(() {
        _video = File(video.path);
        _controller = VideoPlayerController.file(_video!)
          ..initialize().then((_) {
            setState(() {});
            _controller.play();
          });
      });
    }
  }

  Future<void> _predict() async {
    if (_video == null) {
      setState(() {
        _prediction = 'No video to send';
      });
      return;
    }

    var request = http.MultipartRequest(
      'POST',
      Uri.parse('http://192.168.35.138:5000/upload'),
    );

    request.files.add(
      await http.MultipartFile.fromPath('file', _video!.path),
    );

    var response = await request.send();

    if (response.statusCode == 200) {
      var responseData = await http.Response.fromStream(response);
      var result = jsonDecode(responseData.body);
      setState(() {
        _prediction =
            'Tremor Intensity: ' + result['result']['prediction'].toString();
      });
    } else {
      setState(() {
        _prediction = 'Error uploading video';
      });
    }
  }

  void _reset() {
    setState(() {
      _video = null;
      _prediction = '';
    });
    _controller.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: Text('Tremox'),
        backgroundColor: Color.fromARGB(255, 16, 20, 24),
        foregroundColor: Colors.white,
        centerTitle: true,
        titleTextStyle: TextStyle(
            fontFamily: 'Roboto', fontSize: 30, fontWeight: FontWeight.w900),
      ),
      backgroundColor: Color.fromARGB(255, 16, 20, 24),
      body: Center(
        child: Column(
          mainAxisAlignment: MainAxisAlignment.center,
          children: <Widget>[
            if (_video != null)
              Container(
                height: 200,
                child: VideoPlayerScreen(video: _video!),
              ),
            SizedBox(height: 20),
            ElevatedButton(
              style: ElevatedButton.styleFrom(
                foregroundColor: Colors.white, // background
                backgroundColor: Color.fromARGB(255, 229, 14, 139),
              ),
              onPressed: _recordVideo,
              child: Text('Record Video'),
            ),
            SizedBox(height: 20),
            if (_video != null) ...[
              ElevatedButton(
                style: ElevatedButton.styleFrom(
                  foregroundColor:
                      const Color.fromARGB(255, 0, 0, 0), // background
                  backgroundColor: Color.fromARGB(255, 255, 255, 255),
                ),
                onPressed: _predict,
                child: Text('Upload'),
              ),
              SizedBox(height: 10),
              ElevatedButton(
                style: ElevatedButton.styleFrom(
                  foregroundColor: Colors.white, // background
                  backgroundColor: Color.fromARGB(255, 48, 56, 64),
                ),
                onPressed: _reset,
                child: Text('Reset'),
              ),
            ],
            SizedBox(height: 20),
            Text(
              _prediction,
              style: TextStyle(
                fontSize: 20,
                color: Colors.white,
              ),
            ),
            SizedBox(height: 20),
            Text(
              "Note: Record the video at 100cm from the hand",
              style: TextStyle(
                fontSize: 14,
                color: Colors.white,
              ),
            ),
          ],
        ),
      ),
    );
  }
}

class VideoPlayerScreen extends StatefulWidget {
  final File video;

  VideoPlayerScreen({required this.video});

  @override
  _VideoPlayerScreenState createState() => _VideoPlayerScreenState();
}

class _VideoPlayerScreenState extends State<VideoPlayerScreen> {
  late VideoPlayerController _controller;

  @override
  void initState() {
    super.initState();
    _controller = VideoPlayerController.file(widget.video)
      ..initialize().then((_) {
        setState(() {});
        _controller.play();
      });
  }

  @override
  void dispose() {
    super.dispose();
    _controller.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return _controller.value.isInitialized
        ? AspectRatio(
            aspectRatio: _controller.value.aspectRatio,
            child: VideoPlayer(_controller),
          )
        : Container();
  }
}
