#!/usr/bin/env bash
# Crea certificados locales para servir la prueba por HTTPS en la red de la casa, sin mkcert:
#   certs/ca.crt   autoridad certificadora local (se instala UNA vez en el iPhone)
#   certs/ca.key   su llave privada (nunca sale del PC; servir.py no la entrega)
#   certs/cert.pem y certs/key.pem  certificado del servidor para localhost y la IP del PC
# Si la CA ya existe se reutiliza: al cambiar la IP del PC basta con volver a correrlo, sin
# reinstalar nada en el iPhone. iOS exige SAN, serverAuth y validez <= 825 días.
#
# Uso: bash app/nucleo/crear_certificados.sh [IP]   (por defecto, la IP de salida del PC)
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p certs
chmod 700 certs
IP="${1:-$(ip route get 1.1.1.1 2>/dev/null | awk '{for(i=1;i<NF;i++) if($i=="src") print $(i+1)}')}"
[ -n "$IP" ] || { echo "No se pudo averiguar la IP; pásala como argumento"; exit 1; }

if [ ! -f certs/ca.key ]; then
  openssl req -x509 -new -newkey rsa:2048 -nodes -sha256 -days 825 \
    -keyout certs/ca.key -out certs/ca.crt \
    -subj "/CN=Coffee Leaf prueba local CA" \
    -addext "basicConstraints=critical,CA:TRUE" \
    -addext "keyUsage=critical,keyCertSign,cRLSign"
  echo "CA nueva: certs/ca.crt (hay que instalarla en el iPhone)"
fi

cat > certs/servidor.ext <<EOF
basicConstraints=CA:FALSE
keyUsage=critical,digitalSignature,keyEncipherment
extendedKeyUsage=serverAuth
subjectAltName=DNS:localhost,IP:127.0.0.1,IP:${IP}
EOF
openssl req -new -newkey rsa:2048 -nodes -keyout certs/key.pem -out certs/servidor.csr -subj "/CN=${IP}"
openssl x509 -req -in certs/servidor.csr -CA certs/ca.crt -CAkey certs/ca.key -CAcreateserial \
  -out certs/cert.pem -days 825 -sha256 -extfile certs/servidor.ext
rm -f certs/servidor.csr certs/servidor.ext
chmod 600 certs/*.key certs/key.pem
echo "Certificado del servidor para localhost y ${IP}: certs/cert.pem"
