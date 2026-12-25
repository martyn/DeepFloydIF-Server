# Use the specified base image
FROM runpod/pytorch:3.1.1-cu1300-torch2150-ubuntu2404

RUN echo 'echo "Welcome to DeepFloyd IF runpod!"' >> /root/.bashrc
RUN echo 'echo "To start:"' >> /root/.bashrc
RUN echo 'echo "1. Login to huggingface with \`hf auth login\`."' >> /root/.bashrc
RUN echo 'echo "2. Run \`python3 ./generate.py \"An app logo featuring an apple tree with the words Deep Floyd written underneath\"\`"' >> /root/.bashrc
RUN apt-get update && apt-get install zip -y

WORKDIR /IF
COPY requirements.txt ./
# Flask needs a newer blinker than the Ubuntu package, which pip cannot uninstall
RUN pip3 install --no-cache-dir --ignore-installed blinker
# PyTorch comes with the base image
RUN pip3 install --no-cache-dir -r requirements.txt
COPY server.py generate.py ./

ENV HF_HOME=/IF/models/huggingface
RUN mkdir -p /IF/models /IF/output

CMD ["python3", "-u", "server.py"]
