# Use the specified base image
FROM runpod/pytorch:3.10-1.13.1-116-devel

# Clone the required repositories and install dependencies

RUN echo 'echo "Welcome to DeepFloyd IF runpod!"' >> /root/.bashrc
RUN echo 'echo "To start:"' >> /root/.bashrc
RUN echo 'echo "1. Login to huggingface with \`huggingface-cli login\`."' >> /root/.bashrc
RUN echo 'echo "2. Run \`python3 ./generate.py \"An app logo featuring an apple tree with the words Deep Floyd written underneath\"\`"' >> /root/.bashrc
RUN apt-get install zip -y
# deepfloyd_if and diffusers 0.16 need features removed in huggingface-hub 0.26
RUN pip3 install deepfloyd_if==1.0.2rc0 huggingface-hub==0.25.2
RUN pip3 install flask xformers==0.0.16
RUN pip3 install protobuf==3.20.3
RUN pip3 install git+https://github.com/openai/CLIP.git --no-deps
RUN pip3 install flask_autoindex

RUN git clone https://github.com/martyn/DeepFloydIF-Server /IF/

WORKDIR /IF
RUN mkdir /IF/models && mv /root/.cache /IF/models/.cache && ln -sf /IF/models/.cache /root/
RUN mkdir /IF/output

CMD ["python3", "-u", "server.py"]
