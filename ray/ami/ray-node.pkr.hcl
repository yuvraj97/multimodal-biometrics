packer {
  required_plugins {
    amazon = {
      version = ">= 1.2.0"
      source  = "github.com/hashicorp/amazon"
    }
  }
}

variable "region" {
  type    = string
  default = "us-west-2"
}

variable "subnet_id" {
  type    = string
  default = "subnet-0e86bfc548f6f1899"
}

variable "security_group_id" {
  type    = string
  default = "sg-008a2736be08346f8"
}

source "amazon-ebs" "cpu" {
  region            = var.region
  instance_type     = "m5.2xlarge"
  subnet_id         = var.subnet_id
  security_group_id = var.security_group_id
  ssh_username      = "ubuntu"

  source_ami_filter {
    filters = {
      name                = "ubuntu/images/hvm-ssd/ubuntu-jammy-22.04-amd64-server-*"
      root-device-type    = "ebs"
      virtualization-type = "hvm"
      architecture        = "x86_64"
    }
    owners      = ["099720109477"] # Canonical
    most_recent = true
  }

  ami_name        = "ray-biometric-cpu-{{timestamp}}"
  ami_description = "Ray CPU node: preprocessing + head (Ray, pyarrow, Lustre)"

  launch_block_device_mappings {
    device_name           = "/dev/sda1"
    volume_size           = 50
    volume_type           = "gp3"
    iops                  = 3000
    throughput            = 250
    delete_on_termination = true
  }

  tags = {
    Name    = "ray-biometric-cpu-{{timestamp}}"
    Project = "biometric-ray"
    Role    = "cpu"
    Builder = "packer"
  }
}

source "amazon-ebs" "gpu" {
  region            = var.region
  instance_type     = "m5.2xlarge"
  subnet_id         = var.subnet_id
  security_group_id = var.security_group_id
  ssh_username      = "ubuntu"

  source_ami_filter {
    filters = {
      name                = "Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04) *"
      root-device-type    = "ebs"
      virtualization-type = "hvm"
      architecture        = "x86_64"
    }
    owners      = ["898082745236"] # AWS Deep Learning AMI owner
    most_recent = true
  }

  ami_name        = "ray-biometric-gpu-{{timestamp}}"
  ami_description = "Ray GPU node: training (PyTorch, CUDA, cuDNN, NCCL, Lustre)"

  launch_block_device_mappings {
    device_name           = "/dev/sda1"
    volume_size           = 100
    volume_type           = "gp3"
    iops                  = 3000
    throughput            = 250
    delete_on_termination = true
  }

  tags = {
    Name    = "ray-biometric-gpu-{{timestamp}}"
    Project = "biometric-ray"
    Role    = "gpu"
    Builder = "packer"
  }
}

build {
  name = "cpu"
  sources = ["source.amazon-ebs.cpu"]

  provisioner "shell" {
    script           = "provision.sh"
    environment_vars = ["NODE_ROLE=cpu"]
    execute_command  = "sudo -S env {{ .Vars }} bash '{{ .Path }}'"
  }
}

build {
  name = "gpu"
  sources = ["source.amazon-ebs.gpu"]

  provisioner "shell" {
    script           = "provision.sh"
    environment_vars = ["NODE_ROLE=gpu"]
    execute_command  = "sudo -S env {{ .Vars }} bash '{{ .Path }}'"
  }
}
