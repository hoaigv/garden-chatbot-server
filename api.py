import sys
import os
from functools import wraps
from flask import Flask, request, jsonify
from dotenv import load_dotenv
from jose import jwt, JWTError


sys.path.append(os.path.abspath(os.path.dirname(__file__)))


load_dotenv()
PORT = int(os.getenv("PORT", 8082))

SECRET_KEY = os.getenv("JWT_SECRET_KEY")
ALGORITHM = os.getenv("JWT_ALGORITHM", "HS512")
ISSUER = os.getenv("JWT_ISSUER",None)
AUDIENCE = os.getenv("JWT_AUDIENCE",None)


app = Flask(__name__)


def jwt_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        auth_header = request.headers.get("Authorization")
        if not auth_header or not auth_header.startswith("Bearer "):
            return jsonify({"error": "Missing or invalid Authorization header"}), 401

        token = auth_header.split(" ", 1)[1]
        decode_kwargs = {"key": SECRET_KEY, "algorithms": [ALGORITHM]}

        # Audience validation
        if AUDIENCE:
            decode_kwargs["audience"] = AUDIENCE
        else:
            decode_kwargs.setdefault("options", {})["verify_aud"] = False
        # Issuer validation
        if ISSUER:
            decode_kwargs["issuer"] = ISSUER

        try:
            payload = jwt.decode(token, **decode_kwargs)
            email = payload.get("sub")
            if not email:
                return jsonify({"error": "Invalid token: missing 'sub' field"}), 401
            request.user_email = email
        except JWTError as e:
            return jsonify({"error": f"Invalid token: {str(e)}"}), 401
        except Exception as e:
            return jsonify({"error": f"Unexpected error: {str(e)}"}), 500

        return f(*args, **kwargs)
    return decorated_function


import sys, os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "src")))

from agents import handle_user_query


@app.route("/chat", methods=["POST"])
@jwt_required
def chat():
    data = request.get_json(force=True)

    query = data.get("query")
    session_id = data.get("session_id")  # required

    if not query:
        return jsonify({"error": "Missing 'query' field"}), 400
    if not session_id:
        return jsonify({"error": "Missing 'session_id' field"}), 400

    try:
        result = handle_user_query(
            query=query,
            user_email=request.user_email,
            session_id=session_id
        )
        return jsonify(result)
    except ValueError as e:
 
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": f"Internal error: {str(e)}"}), 500

# ---------- Run server ----------
if __name__ == "__main__":
    print(f"🚀 Chatbot server running on http://localhost:{PORT}")
    app.run(host="0.0.0.0", port=PORT, debug=True)
