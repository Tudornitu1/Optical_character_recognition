from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from ocr import OCR  # Assuming your file is ocr.py and the class is OCR
import numpy as np

HOST_NAME = 'localhost'
PORT_NUMBER = 8000
HIDDEN_NODE_COUNT = 15

# Load data samples and labels into matrix
# Make sure these files are in the same directory!
try:
    data_matrix = np.loadtxt(open('data.csv', 'rb'), delimiter = ',')
    data_labels = np.loadtxt(open('dataLabels.csv', 'rb'))
except IOError:
    print("Error: Could not find 'data.csv' or 'dataLabels.csv'.")
    print("Please download 'semeion.data' from the aosabook repository,")
    print("rename it to 'data.csv', and create 'dataLabels.csv' from the first column.")
    exit()


# Convert from numpy ndarrays to python lists
data_matrix = data_matrix.tolist()
data_labels = data_labels.tolist()

# If a neural network file does not exist, train it using all 5000 existing data samples.
# Based on data collected from neural_network_design.py, 15 is the optimal number
# for hidden nodes
# The original file uses 5000 samples, but semeion.data has 1593. 
# Using len(data_labels) is safer.
print("Training network... this may take a minute.")
nn = OCR(HIDDEN_NODE_COUNT, data_matrix, data_labels, list(range(len(data_labels))))
print("Network training complete.")

# FIX 1: Inherit from BaseHTTPRequestHandler directly
class JSONHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        try:
            # Map the root path '/' to 'ocr.html'
            if self.path == '/':
                self.path = '/ocr.html'

            # Define the content-type based on file extension
            if self.path.endswith(".html"):
                mimetype = 'text/html'
            elif self.path.endswith(".js"):
                mimetype = 'application/javascript'
            elif self.path.endswith(".css"):
                mimetype = 'text/css'
            else:
                # If it's not a file we recognize, send a 404
                self.send_error(404, 'File Not Found: %s' % self.path)
                return

            # Open and send the file
            # We strip the leading '/' from the path
            with open(self.path[1:], 'rb') as f:
                self.send_response(200)
                self.send_header('Content-type', mimetype)
                self.end_headers()
                self.wfile.write(f.read())
        
        except FileNotFoundError:
            self.send_error(404, 'File Not Found: %s' % self.path)
        except Exception as e:
            self.send_error(500, f'Server Error: {e}')
            
    def do_POST(self): # 's' is conventionally 'self'
        response_code = 200
        response = ""
        
        # Read request body
        var_len = int(self.headers.get('Content-Length'))
        content = self.rfile.read(var_len)
        payload = json.loads(content)

        if payload.get('train'):
            nn.train(payload['trainArray'])
            nn.save()
        elif payload.get('predict'):
            try:
                # FIX 2: Do NOT cast payload['image'] to a string
                result = nn.predict(payload['image'])
                response = {"type": "test", "result": int(result)} # Ensure result is JSON-serializable
            except Exception as e:
                print(f"Error during prediction: {e}")
                response_code = 500
        else:
            response_code = 400

        self.send_response(response_code)
        self.send_header("Content-type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        
        if response:
            # FIX 3: Encode the response string to bytes
            self.wfile.write(bytes(json.dumps(response), "utf-8"))
        return

if __name__ == '__main__':
    # FIX 4: Use HTTPServer directly
    server_class = HTTPServer
    httpd = server_class((HOST_NAME, PORT_NUMBER), JSONHandler)
    
    print(f"Server started on http://{HOST_NAME}:{PORT_NUMBER}")
    
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nServer shutting down.")
        pass
    else:
        print ("Unexpected server exception occurred.")
    finally:
        httpd.server_close()